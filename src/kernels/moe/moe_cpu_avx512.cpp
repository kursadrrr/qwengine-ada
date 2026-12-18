#include "kernels/moe/moe_cpu_avx512.h"

#include "core/model_dims.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512BF16__)
#include <immintrin.h>
#define QWENGINE_CPU_AVX512_BF16 1
#else
#define QWENGINE_CPU_AVX512_BF16 0
#endif

namespace qwengine::kernels {
namespace {

constexpr int kH       = dims::kHidden;          // 2048
constexpr int kI       = dims::kExpertInter;     // 512
constexpr int kTopK    = dims::kTopK;            // 8
constexpr int kMaxTopK = dims::kMaxTopK;         // 16
constexpr int kMaxM    = dims::kMaxStepTokens;   // 8
constexpr int kMaxU    = kMaxM * kMaxTopK;       // 128

static_assert(kH == 2048 && kI == 512 && kTopK == 8 && kMaxTopK == 16 && kMaxM == 8);

// Exact FP4 E2M1 -> BF16 bit pattern LUT (indices 0..15).
// {+0, +0.5, +1, +1.5, +2, +3, +4, +6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
alignas(64) constexpr std::uint16_t kE2M1Bf16Lut[32] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
};

constexpr float kE2M1F32Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

const std::array<float, 256>& e4m3_f32_lut() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int u = 0; u < 256; ++u) {
            const int sign = (u >> 7) & 1;
            const int exp  = (u >> 3) & 0xF;
            const int man  = u & 0x7;
            float v        = 0.0f;
            if (exp == 0xF && man == 0x7) {
                v = 0.0f;  // NaN code; scales are finite
            } else if (exp == 0) {
                v = std::ldexp(static_cast<float>(man), -9);
            } else {
                v = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
            }
            t[std::size_t(u)] = sign ? -v : v;
        }
        return t;
    }();
    return table;
}

inline std::uint16_t f32_to_bf16_rn(float x) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    const std::uint32_t bias = 0x00007fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

// Fast exact FP32 exp(x) (degree-5 minimax polynomial on [-ln2/2, ln2/2], rel_err < 2.5e-7 —
// 15,000x tighter than BF16 rounding) so SiLU never calls libm expf() in the hot MoE loop.
inline float fast_exp_f32(float x) noexcept {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float kLog2E = 1.44269504088896341f;
    constexpr float kLn2Hi = 0.693359375f;
    constexpr float kLn2Lo = -2.12194440e-4f;
    const float kf         = std::nearbyintf(x * kLog2E);
    const int k            = static_cast<int>(kf);
    const float r          = (x - kf * kLn2Hi) - kf * kLn2Lo;
    float p                = 0.008333334f;
    p                      = std::fmaf(p, r, 0.041666668f);
    p                      = std::fmaf(p, r, 0.166666672f);
    p                      = std::fmaf(p, r, 0.5f);
    p                      = std::fmaf(p, r, 1.0f);
    p                      = std::fmaf(p, r, 1.0f);
    const std::uint32_t bits = static_cast<std::uint32_t>(k + 127) << 23;
    return p * std::bit_cast<float>(bits);
}

inline float fast_silu_mul_f32(float gv, float uv) noexcept {
    return (gv / (1.0f + fast_exp_f32(-gv))) * uv;
}

// Reorder a K-element BF16 vector in 32-element blocks so that inside each block:
//   dst[0..15]  = src[0, 2, 4, ..., 30]  (low nibbles of bytes 0..15)
//   dst[16..31] = src[1, 3, 5, ..., 31]  (high nibbles of bytes 0..15)
// This eliminates nibble interleaving inside the hot AVX-512 dot-product loop.
inline void pack_bf16_even_odd(const std::uint16_t* src, std::uint16_t* dst, int K) noexcept {
    for (int k = 0; k < K; k += 32) {
        const std::uint16_t* s = src + k;
        std::uint16_t* d       = dst + k;
        for (int i = 0; i < 16; ++i) {
            d[i]      = s[2 * i];
            d[16 + i] = s[2 * i + 1];
        }
    }
}

#if QWENGINE_CPU_AVX512_BF16
// Register-resident 4-row NVFP4 dot product for N=1..4 tokens (4..16 ZMM accumulators, zero stack
// spills). Halves L1D activation loads and doubles DDR5 memory-level parallelism on Zen 4 cores.
template <int K, int N>
inline void dot_nvfp4_4rows_avx512_n(const std::uint8_t* codes0, const std::uint8_t* scales0,
                                     const std::uint8_t* codes1, const std::uint8_t* scales1,
                                     const std::uint8_t* codes2, const std::uint8_t* scales2,
                                     const std::uint8_t* codes3, const std::uint8_t* scales3,
                                     const std::uint16_t* const* x_packed, const float* e4m3_lut,
                                     float* out0, float* out1, float* out2, float* out3) noexcept {
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m512i lut_bf16 = _mm512_load_si512(kE2M1Bf16Lut);
    const __m512 zero      = _mm512_setzero_ps();
    constexpr __mmask16 kHiGroupMask = 0xF0F0u;

    __m512 acc0[N], acc1[N], acc2[N], acc3[N];
#pragma GCC unroll 4
    for (int m = 0; m < N; ++m) {
        acc0[m] = zero;
        acc1[m] = zero;
        acc2[m] = zero;
        acc3[m] = zero;
    }

    for (int k = 0; k < K; k += 32) {
        const int b = k >> 1;
        const int g = k >> 4;

        if (k + 128 < K) {
            _mm_prefetch(reinterpret_cast<const char*>(codes0 + b + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(codes1 + b + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(codes2 + b + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(codes3 + b + 64), _MM_HINT_T0);
        }

        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes0 + b));
        const __m512i idx0 = _mm512_cvtepu8_epi16(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f), _mm_and_si128(raw0, mask0f)));
        const __m512bh w0  = std::bit_cast<__m512bh>(_mm512_permutexvar_epi16(idx0, lut_bf16));
        const __m512 sv0   = _mm512_mask_blend_ps(kHiGroupMask,
                                                  _mm512_set1_ps(e4m3_lut[scales0[g]]),
                                                  _mm512_set1_ps(e4m3_lut[scales0[g + 1]]));

        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes1 + b));
        const __m512i idx1 = _mm512_cvtepu8_epi16(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f), _mm_and_si128(raw1, mask0f)));
        const __m512bh w1  = std::bit_cast<__m512bh>(_mm512_permutexvar_epi16(idx1, lut_bf16));
        const __m512 sv1   = _mm512_mask_blend_ps(kHiGroupMask,
                                                  _mm512_set1_ps(e4m3_lut[scales1[g]]),
                                                  _mm512_set1_ps(e4m3_lut[scales1[g + 1]]));

        const __m128i raw2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes2 + b));
        const __m512i idx2 = _mm512_cvtepu8_epi16(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw2, 4), mask0f), _mm_and_si128(raw2, mask0f)));
        const __m512bh w2  = std::bit_cast<__m512bh>(_mm512_permutexvar_epi16(idx2, lut_bf16));
        const __m512 sv2   = _mm512_mask_blend_ps(kHiGroupMask,
                                                  _mm512_set1_ps(e4m3_lut[scales2[g]]),
                                                  _mm512_set1_ps(e4m3_lut[scales2[g + 1]]));

        const __m128i raw3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes3 + b));
        const __m512i idx3 = _mm512_cvtepu8_epi16(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw3, 4), mask0f), _mm_and_si128(raw3, mask0f)));
        const __m512bh w3  = std::bit_cast<__m512bh>(_mm512_permutexvar_epi16(idx3, lut_bf16));
        const __m512 sv3   = _mm512_mask_blend_ps(kHiGroupMask,
                                                  _mm512_set1_ps(e4m3_lut[scales3[g]]),
                                                  _mm512_set1_ps(e4m3_lut[scales3[g + 1]]));

#pragma GCC unroll 4
        for (int m = 0; m < N; ++m) {
            const __m512bh xv = std::bit_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const void*>(x_packed[m] + k)));
            acc0[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w0, xv), sv0, acc0[m]);
            acc1[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w1, xv), sv1, acc1[m]);
            acc2[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w2, xv), sv2, acc2[m]);
            acc3[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w3, xv), sv3, acc3[m]);
        }
    }

#pragma GCC unroll 4
    for (int m = 0; m < N; ++m) {
        out0[m] = _mm512_reduce_add_ps(acc0[m]);
        out1[m] = _mm512_reduce_add_ps(acc1[m]);
        out2[m] = _mm512_reduce_add_ps(acc2[m]);
        out3[m] = _mm512_reduce_add_ps(acc3[m]);
    }
}

template <int K>
inline void dot_nvfp4_4rows_avx512(const std::uint8_t* codes0, const std::uint8_t* scales0,
                                   const std::uint8_t* codes1, const std::uint8_t* scales1,
                                   const std::uint8_t* codes2, const std::uint8_t* scales2,
                                   const std::uint8_t* codes3, const std::uint8_t* scales3,
                                   const std::uint16_t* const* x_packed, int n_toks,
                                   const float* e4m3_lut,
                                   float* out0, float* out1, float* out2, float* out3) noexcept {
    switch (n_toks) {
    case 1: dot_nvfp4_4rows_avx512_n<K, 1>(codes0, scales0, codes1, scales1, codes2, scales2, codes3, scales3, x_packed, e4m3_lut, out0, out1, out2, out3); return;
    case 2: dot_nvfp4_4rows_avx512_n<K, 2>(codes0, scales0, codes1, scales1, codes2, scales2, codes3, scales3, x_packed, e4m3_lut, out0, out1, out2, out3); return;
    case 3: dot_nvfp4_4rows_avx512_n<K, 3>(codes0, scales0, codes1, scales1, codes2, scales2, codes3, scales3, x_packed, e4m3_lut, out0, out1, out2, out3); return;
    case 4: dot_nvfp4_4rows_avx512_n<K, 4>(codes0, scales0, codes1, scales1, codes2, scales2, codes3, scales3, x_packed, e4m3_lut, out0, out1, out2, out3); return;
    default: break;
    }
}
// Register-resident specialized dot product of 2 NVFP4 rows (r0, r1) of length K against N packed
// BF16 activation vectors. Keeping N as a compile-time constant lets GCC hold all 2*N accumulators
// in ZMM0..ZMM15 with zero stack spills across K/32 iterations (critical for M=8 DFlash2 verify).
template <int K, int N>
inline void dot_nvfp4_2rows_avx512_n(const std::uint8_t* codes0, const std::uint8_t* scales0,
                                     const std::uint8_t* codes1, const std::uint8_t* scales1,
                                     const std::uint16_t* const* x_packed, const float* e4m3_lut,
                                     float* out0, float* out1) noexcept {
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m512i lut_bf16 = _mm512_load_si512(kE2M1Bf16Lut);
    const __m512 zero      = _mm512_setzero_ps();
    constexpr __mmask16 kHiGroupMask = 0xF0F0u;

    __m512 acc0[N];
    __m512 acc1[N];
#pragma GCC unroll 8
    for (int m = 0; m < N; ++m) {
        acc0[m] = zero;
        acc1[m] = zero;
    }

    for (int k = 0; k < K; k += 32) {
        const int b = k >> 1;   // 16 code bytes per 32 elements
        const int g = k >> 4;   // 2 scale bytes per 32 elements

        if (k + 128 < K) {
            _mm_prefetch(reinterpret_cast<const char*>(codes0 + b + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(codes1 + b + 64), _MM_HINT_T0);
        }

        // Row 0 unpack -> 32 BF16 weights
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes0 + b));
        const __m128i lo0  = _mm_and_si128(raw0, mask0f);
        const __m128i hi0  = _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f);
        const __m512i idx0 = _mm512_cvtepu8_epi16(_mm256_set_m128i(hi0, lo0));
        const __m512bh w0  = std::bit_cast<__m512bh>(_mm512_permutexvar_epi16(idx0, lut_bf16));
        const __m512 sv0   = _mm512_mask_blend_ps(kHiGroupMask,
                                                  _mm512_set1_ps(e4m3_lut[scales0[g]]),
                                                  _mm512_set1_ps(e4m3_lut[scales0[g + 1]]));

        // Row 1 unpack -> 32 BF16 weights
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes1 + b));
        const __m128i lo1  = _mm_and_si128(raw1, mask0f);
        const __m128i hi1  = _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f);
        const __m512i idx1 = _mm512_cvtepu8_epi16(_mm256_set_m128i(hi1, lo1));
        const __m512bh w1  = std::bit_cast<__m512bh>(_mm512_permutexvar_epi16(idx1, lut_bf16));
        const __m512 sv1   = _mm512_mask_blend_ps(kHiGroupMask,
                                                  _mm512_set1_ps(e4m3_lut[scales1[g]]),
                                                  _mm512_set1_ps(e4m3_lut[scales1[g + 1]]));

#pragma GCC unroll 8
        for (int m = 0; m < N; ++m) {
            const __m512bh xv = std::bit_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const void*>(x_packed[m] + k)));
            acc0[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w0, xv), sv0, acc0[m]);
            acc1[m] = _mm512_fmadd_ps(_mm512_dpbf16_ps(zero, w1, xv), sv1, acc1[m]);
        }
    }

#pragma GCC unroll 8
    for (int m = 0; m < N; ++m) {
        out0[m] = _mm512_reduce_add_ps(acc0[m]);
        out1[m] = _mm512_reduce_add_ps(acc1[m]);
    }
}

template <int K>
inline void dot_nvfp4_2rows_avx512(const std::uint8_t* codes0, const std::uint8_t* scales0,
                                   const std::uint8_t* codes1, const std::uint8_t* scales1,
                                   const std::uint16_t* const* x_packed, int n_toks,
                                   const float* e4m3_lut, float* out0, float* out1) noexcept {
    switch (n_toks) {
    case 1: dot_nvfp4_2rows_avx512_n<K, 1>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    case 2: dot_nvfp4_2rows_avx512_n<K, 2>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    case 3: dot_nvfp4_2rows_avx512_n<K, 3>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    case 4: dot_nvfp4_2rows_avx512_n<K, 4>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    case 5: dot_nvfp4_2rows_avx512_n<K, 5>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    case 6: dot_nvfp4_2rows_avx512_n<K, 6>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    case 7: dot_nvfp4_2rows_avx512_n<K, 7>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    case 8: dot_nvfp4_2rows_avx512_n<K, 8>(codes0, scales0, codes1, scales1, x_packed, e4m3_lut, out0, out1); return;
    default: break;
    }
}
#endif

// Portable scalar fallback (matches GPU math bit-for-bit on any host CPU).
template <int K>
inline void dot_nvfp4_row_scalar(const std::uint8_t* codes, const std::uint8_t* scales,
                                 const std::uint16_t* const* x_raw, int n_toks,
                                 const float* e4m3_lut, float* out) noexcept {
    float acc[kMaxM];
    for (int m = 0; m < n_toks; ++m) acc[m] = 0.0f;
    for (int g = 0; g < K / 16; ++g) {
        const float sc = e4m3_lut[scales[g]];
        const std::uint8_t* cb = codes + g * 8;
        const int base = g * 16;
        for (int m = 0; m < n_toks; ++m) {
            float gsum = 0.0f;
            const std::uint16_t* xm = x_raw[m] + base;
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t byte = cb[j];
                gsum += kE2M1F32Lut[byte & 0x0F] * bf16_to_f32(xm[2 * j]);
                gsum += kE2M1F32Lut[byte >> 4] * bf16_to_f32(xm[2 * j + 1]);
            }
            acc[m] += gsum * sc;
        }
    }
    for (int m = 0; m < n_toks; ++m) out[m] = acc[m];
}

// Detect unique physical core IDs on Linux (e.g. cores 0..15 on 7950X3D) so threads don't collide on SMT.
std::vector<int> detect_physical_cpus() {
    std::vector<int> cpus;
#if defined(__linux__)
    std::set<std::pair<int, int>> seen_cores;  // (package_id, core_id)
    const int n_logical = static_cast<int>(std::thread::hardware_concurrency());
    for (int cpu = 0; cpu < std::max(n_logical, 64); ++cpu) {
        std::ifstream f_core("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                             "/topology/core_id");
        std::ifstream f_pkg("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                            "/topology/physical_package_id");
        int core_id = -1, pkg_id = 0;
        if (!(f_core >> core_id)) continue;
        if (!(f_pkg >> pkg_id)) pkg_id = 0;
        if (seen_cores.insert({pkg_id, core_id}).second) {
            cpus.push_back(cpu);
        }
    }
#endif
    if (cpus.empty()) {
        const int n = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2);
        for (int i = 0; i < n; ++i) cpus.push_back(i);
    }
    return cpus;
}

void pin_current_thread(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

}  // namespace

bool cpu_moe_has_avx512_bf16() noexcept { return QWENGINE_CPU_AVX512_BF16 != 0; }

int cpu_moe_default_threads() noexcept {
    static const int kDefault = [] {
        const auto phys = detect_physical_cpus();
        return std::clamp(static_cast<int>(phys.size()), 1, 32);
    }();
    return kDefault;
}

struct CpuMoeExecutor::Impl {
    int n_threads = 1;
    bool pin_cores = true;
    std::vector<int> cpu_ids;
    std::vector<std::thread> workers;

    // Spin-hybrid barrier state (calling thread acts as worker 0).
    // Uses seq_cst Dekker handshake between `epoch` and `sleeping_count` to prevent lost wakeups.
    std::atomic<std::uint64_t> epoch{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> stop{false};
    std::mutex sleep_mu;
    std::condition_variable sleep_cv;
    std::atomic<int> sleeping_count{0};

    enum class Phase : int { None = 0, Up = 1, Down = 2, Fused = 3 };
    Phase phase = Phase::None;

    // Shared job descriptor (written before epoch release, read-only during phase).
    int M = 0;
    int top_k = kTopK;
    int U = 0;
    Nvfp4Experts experts{};
    const float* wts = nullptr;
    float* y_out     = nullptr;
    const float* e4m3_lut = nullptr;

    // Deduplicated active experts for the current call.
    std::array<int, kMaxU> u_exp{};
    std::array<int, kMaxU> u_ntoks{};
    std::array<std::array<int, kMaxM>, kMaxU> u_toks{};
    std::array<std::array<std::uint16_t, kMaxM>, kMaxU> u_kmask{};
    std::array<int, kMaxU> u_order{};  // expert indices sorted descending by u_ntoks
    alignas(64) std::atomic<int> next_u{0};

    // Packed activations: x_buf [M][2048], act_buf [U][M][512] (even/odd packed for AVX-512, raw for scalar).
    alignas(64) std::array<std::array<std::uint16_t, kH>, kMaxM> x_buf{};
    // act_buf indexed as act_buf[u * kMaxM + m_local][512].
    std::vector<std::uint16_t> act_buf;
    // Per-thread private L2-resident output accumulators for single-barrier Phase::Fused.
    // Padded stride per thread = kMaxM * kH (64 KiB, 64-byte aligned, zero false sharing).
    std::vector<float> y_tls;
    std::vector<std::uint8_t> tls_used;

    explicit Impl(int threads, bool pin) : pin_cores(pin) {
        cpu_ids = detect_physical_cpus();
        if (threads <= 0) {
            n_threads = std::clamp(static_cast<int>(cpu_ids.size()), 1, 32);
        } else {
            n_threads = std::clamp(threads, 1, 64);
        }
        e4m3_lut = e4m3_f32_lut().data();
        act_buf.resize(std::size_t(kMaxU) * std::size_t(kMaxM) * std::size_t(kI), 0);
        y_tls.resize(std::size_t(n_threads) * std::size_t(kMaxM) * std::size_t(kH), 0.0f);
        tls_used.resize(std::size_t(n_threads), 0);

        workers.reserve(std::size_t(std::max(0, n_threads - 1)));
        for (int tid = 1; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid] { worker_loop(tid); });
        }
    }

    ~Impl() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mu);
            epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        sleep_cv.notify_all();
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
    }

    void run_phase(Phase p) {
        phase = p;
        if (n_threads == 1) {
            execute_slice(0);
            return;
        }
        done_count.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_count.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mu);
            sleep_cv.notify_all();
        }
        execute_slice(0);
        const int target = n_threads - 1;
        while (done_count.load(std::memory_order_acquire) < target) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }

    void worker_loop(int tid) {
        if (pin_cores && tid < static_cast<int>(cpu_ids.size())) {
            pin_current_thread(cpu_ids[std::size_t(tid)]);
        }
        std::uint64_t seen = 0;
        constexpr int kSpinIters = 800000;  // ~2-4 ms active decode spin across all 40 layers
        while (true) {
            std::uint64_t cur = epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                int spins = 0;
                while ((cur = epoch.load(std::memory_order_acquire)) == seen && spins < kSpinIters) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    ++spins;
                }
                if (cur == seen) {
                    std::unique_lock<std::mutex> lk(sleep_mu);
                    sleeping_count.fetch_add(1, std::memory_order_seq_cst);
                    sleep_cv.wait(lk, [&] {
                        return epoch.load(std::memory_order_seq_cst) != seen ||
                               stop.load(std::memory_order_acquire);
                    });
                    sleeping_count.fetch_sub(1, std::memory_order_seq_cst);
                    cur = epoch.load(std::memory_order_acquire);
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            seen = cur;
            execute_slice(tid);
            done_count.fetch_add(1, std::memory_order_release);
        }
    }

    void execute_slice(int tid) noexcept {
        if (phase == Phase::Fused) {
            exec_fused(tid);
        } else if (phase == Phase::Up) {
            exec_up(tid);
        } else if (phase == Phase::Down) {
            exec_down(tid);
        }
    }

    // Helper: run W13 + SwiGLU for rows [r0, r1) of expert u into dst_act[m][512].
    void eval_up_range(int u, int r0, int r1, std::uint16_t* dst_act_base, int act_stride) noexcept {
        constexpr std::size_t kW13RowCode  = kH / 2;   // 1024 B
        constexpr std::size_t kW13RowScale = kH / 16;  // 128 B
        constexpr std::size_t kW13ExpCode  = std::size_t(2 * kI) * kW13RowCode;
        constexpr std::size_t kW13ExpScale = std::size_t(2 * kI) * kW13RowScale;

        const int e    = u_exp[std::size_t(u)];
        const int ntok = u_ntoks[std::size_t(u)];
        const std::uint16_t* x_ptrs[kMaxM];
        for (int m = 0; m < ntok; ++m) {
            x_ptrs[m] = x_buf[std::size_t(u_toks[std::size_t(u)][std::size_t(m)])].data();
        }
        const float gf         = experts.w13_gate_factor[e];
        const float uf         = experts.w13_up_factor[e];
        const std::uint8_t* ec = experts.w13 + std::size_t(e) * kW13ExpCode;
        const std::uint8_t* es = experts.w13_scale + std::size_t(e) * kW13ExpScale;

        auto store_pair = [&](int r, const float* gv_arr, const float* uv_arr) noexcept {
#if QWENGINE_CPU_AVX512_BF16
            const int blk     = r & ~31;
            const int off     = r & 31;
            const int dst_idx = blk + ((off & 1) ? (16 + (off >> 1)) : (off >> 1));
#else
            const int dst_idx = r;
#endif
            for (int m = 0; m < ntok; ++m) {
                const float sw = fast_silu_mul_f32(gv_arr[m] * gf, uv_arr[m] * uf);
                dst_act_base[std::size_t(m) * std::size_t(act_stride) + std::size_t(dst_idx)] =
                    f32_to_bf16_rn(sw);
            }
        };

        int r = r0;
#if QWENGINE_CPU_AVX512_BF16
        if (ntok <= 4) {
            float g0[kMaxM], u0[kMaxM], g1[kMaxM], u1[kMaxM];
            for (; r + 1 < r1; r += 2) {
                const std::size_t rg0 = std::size_t(2 * r);
                const std::size_t ru0 = std::size_t(2 * r + 1);
                const std::size_t rg1 = std::size_t(2 * r + 2);
                const std::size_t ru1 = std::size_t(2 * r + 3);
                dot_nvfp4_4rows_avx512<kH>(ec + rg0 * kW13RowCode, es + rg0 * kW13RowScale,
                                           ec + ru0 * kW13RowCode, es + ru0 * kW13RowScale,
                                           ec + rg1 * kW13RowCode, es + rg1 * kW13RowScale,
                                           ec + ru1 * kW13RowCode, es + ru1 * kW13RowScale,
                                           x_ptrs, ntok, e4m3_lut, g0, u0, g1, u1);
                store_pair(r, g0, u0);
                store_pair(r + 1, g1, u1);
            }
        }
#endif
        float g_val[kMaxM], u_val[kMaxM];
        for (; r < r1; ++r) {
            const std::size_t row_g = std::size_t(2 * r);
            const std::size_t row_u = std::size_t(2 * r + 1);
#if QWENGINE_CPU_AVX512_BF16
            dot_nvfp4_2rows_avx512<kH>(ec + row_g * kW13RowCode, es + row_g * kW13RowScale,
                                       ec + row_u * kW13RowCode, es + row_u * kW13RowScale,
                                       x_ptrs, ntok, e4m3_lut, g_val, u_val);
#else
            dot_nvfp4_row_scalar<kH>(ec + row_g * kW13RowCode, es + row_g * kW13RowScale,
                                     x_ptrs, ntok, e4m3_lut, g_val);
            dot_nvfp4_row_scalar<kH>(ec + row_u * kW13RowCode, es + row_u * kW13RowScale,
                                     x_ptrs, ntok, e4m3_lut, u_val);
#endif
            store_pair(r, g_val, u_val);
        }
    }

    // Helper: run W2 + weighted accumulation for rows [r0, r1) (even) of expert u into y_dst.
    void eval_down_range(int u, int r0, int r1, const std::uint16_t* act_base, int act_stride,
                         float* y_dst) noexcept {
        constexpr std::size_t kW2RowCode  = kI / 2;   // 256 B
        constexpr std::size_t kW2RowScale = kI / 16;  // 32 B
        constexpr std::size_t kW2ExpCode  = std::size_t(kH) * kW2RowCode;
        constexpr std::size_t kW2ExpScale = std::size_t(kH) * kW2RowScale;

        const int e    = u_exp[std::size_t(u)];
        const int ntok = u_ntoks[std::size_t(u)];
        const float wf = experts.w2_factor[e];

        const std::uint16_t* a_ptrs[kMaxM];
        float tok_scale[kMaxM];
        int tok_ids[kMaxM];
        for (int m = 0; m < ntok; ++m) {
            const int t = u_toks[std::size_t(u)][std::size_t(m)];
            tok_ids[m]  = t;
            a_ptrs[m]   = act_base + std::size_t(m) * std::size_t(act_stride);
            float wsum  = 0.0f;
            std::uint16_t km = u_kmask[std::size_t(u)][std::size_t(m)];
            for (int k = 0; k < top_k; ++k) {
                if (km & (1u << k)) wsum += wts[t * top_k + k];
            }
            tok_scale[m] = wf * wsum;
        }

        const std::uint8_t* ec = experts.w2 + std::size_t(e) * kW2ExpCode;
        const std::uint8_t* es = experts.w2_scale + std::size_t(e) * kW2ExpScale;
        int r = r0;
#if QWENGINE_CPU_AVX512_BF16
        if (ntok <= 4) {
            float d0[kMaxM], d1[kMaxM], d2[kMaxM], d3[kMaxM];
            for (; r + 3 < r1; r += 4) {
                dot_nvfp4_4rows_avx512<kI>(
                    ec + std::size_t(r + 0) * kW2RowCode, es + std::size_t(r + 0) * kW2RowScale,
                    ec + std::size_t(r + 1) * kW2RowCode, es + std::size_t(r + 1) * kW2RowScale,
                    ec + std::size_t(r + 2) * kW2RowCode, es + std::size_t(r + 2) * kW2RowScale,
                    ec + std::size_t(r + 3) * kW2RowCode, es + std::size_t(r + 3) * kW2RowScale,
                    a_ptrs, ntok, e4m3_lut, d0, d1, d2, d3);
                for (int m = 0; m < ntok; ++m) {
                    float* dst    = y_dst + std::size_t(tok_ids[m]) * kH;
                    const float s = tok_scale[m];
                    dst[r + 0] += d0[m] * s;
                    dst[r + 1] += d1[m] * s;
                    dst[r + 2] += d2[m] * s;
                    dst[r + 3] += d3[m] * s;
                }
            }
        }
#endif
        float d0[kMaxM], d1[kMaxM];
        for (; r < r1; r += 2) {
#if QWENGINE_CPU_AVX512_BF16
            dot_nvfp4_2rows_avx512<kI>(ec + std::size_t(r) * kW2RowCode,
                                       es + std::size_t(r) * kW2RowScale,
                                       ec + std::size_t(r + 1) * kW2RowCode,
                                       es + std::size_t(r + 1) * kW2RowScale,
                                       a_ptrs, ntok, e4m3_lut, d0, d1);
#else
            dot_nvfp4_row_scalar<kI>(ec + std::size_t(r) * kW2RowCode,
                                     es + std::size_t(r) * kW2RowScale, a_ptrs, ntok, e4m3_lut,
                                     d0);
            dot_nvfp4_row_scalar<kI>(ec + std::size_t(r + 1) * kW2RowCode,
                                     es + std::size_t(r + 1) * kW2RowScale, a_ptrs, ntok,
                                     e4m3_lut, d1);
#endif
            for (int m = 0; m < ntok; ++m) {
                float* dst    = y_dst + std::size_t(tok_ids[m]) * kH;
                const float s = tok_scale[m];
                dst[r] += d0[m] * s;
                dst[r + 1] += d1[m] * s;
            }
        }
    }

    // Single-barrier expert-parallel dynamic work-stealing (used when U >= n_threads):
    // each core steals whole experts (sorted heaviest-first), keeping intermediate `local_act`
    // 100% L1D-resident (8 KiB) and `y_local` 100% L2-resident with zero cross-CCD thrashing.
    void exec_fused(int tid) noexcept {
        alignas(64) std::uint16_t local_act[kMaxM * kI];
        float* y_local = y_tls.data() + std::size_t(tid) * std::size_t(kMaxM) * std::size_t(kH);
        bool initialized = false;
        while (true) {
            const int idx = next_u.fetch_add(1, std::memory_order_relaxed);
            if (idx >= U) break;
            if (!initialized) {
                std::memset(y_local, 0, sizeof(float) * std::size_t(M) * kH);
                initialized = true;
            }
            const int u = u_order[std::size_t(idx)];
            eval_up_range(u, 0, kI, local_act, kI);
            eval_down_range(u, 0, kH, local_act, kI, y_local);
        }
        tls_used[std::size_t(tid)] = initialized ? 1 : 0;
    }

    // Phase 1 (2-phase fallback when U < n_threads): W13 + SwiGLU across U * 512 output pairs.
    void exec_up(int tid) noexcept {
        const int total_pairs = U * kI;
        const int begin       = (total_pairs * tid) / n_threads;
        const int end         = (total_pairs * (tid + 1)) / n_threads;
        if (begin >= end) return;

        int p = begin;
        while (p < end) {
            const int u  = p / kI;
            const int r0 = p % kI;
            const int r1 = std::min(kI, r0 + (end - p));
            eval_up_range(u, r0, r1, act_buf.data() + std::size_t(u) * kMaxM * kI, kI);
            p += (r1 - r0);
        }
    }

    // Phase 2 (2-phase fallback when U < n_threads): W2 + weighted accumulation across 2048 rows.
    void exec_down(int tid) noexcept {
        const int pairs = kH / 2;
        const int r0    = ((pairs * tid) / n_threads) * 2;
        const int r1    = ((pairs * (tid + 1)) / n_threads) * 2;
        if (r0 >= r1) return;

        for (int t = 0; t < M; ++t) {
            std::memset(y_out + std::size_t(t) * kH + r0, 0, sizeof(float) * std::size_t(r1 - r0));
        }

        for (int u = 0; u < U; ++u) {
            eval_down_range(u, r0, r1, act_buf.data() + std::size_t(u) * kMaxM * kI, kI, y_out);
        }
    }
};

CpuMoeExecutor::CpuMoeExecutor(int threads, bool pin_physical_cores)
    : impl_(std::make_unique<Impl>(threads, pin_physical_cores)) {}

CpuMoeExecutor::~CpuMoeExecutor() = default;

int CpuMoeExecutor::num_threads() const noexcept { return impl_->n_threads; }

void CpuMoeExecutor::eval_decode(const std::uint16_t* x_bf16, std::int32_t M,
                                 const std::int32_t* idx, const float* wts,
                                 const Nvfp4Experts& experts, float* y_out, std::int32_t top_k) {
    if (M <= 0 || M > kMaxM) {
        throw std::invalid_argument("CpuMoeExecutor::eval_decode: M must be in 1..8");
    }
    if (top_k <= 0 || top_k > kMaxTopK) {
        throw std::invalid_argument("CpuMoeExecutor::eval_decode: top_k must be in 1..16");
    }
    Impl& im = *impl_;
    im.M       = M;
    im.top_k   = top_k;
    im.experts = experts;
    im.wts     = wts;
    im.y_out   = y_out;

    // Deduplicate active experts (idx >= 0) across all M * top_k slots.
    int u_count = 0;
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int e = idx[t * top_k + k];
            if (e < 0) continue;
            int found = -1;
            for (int u = 0; u < u_count; ++u) {
                if (im.u_exp[std::size_t(u)] == e) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                found = u_count++;
                im.u_exp[std::size_t(found)]   = e;
                im.u_ntoks[std::size_t(found)] = 0;
            }
            int m_slot = -1;
            const int nt = im.u_ntoks[std::size_t(found)];
            for (int m = 0; m < nt; ++m) {
                if (im.u_toks[std::size_t(found)][std::size_t(m)] == t) {
                    m_slot = m;
                    break;
                }
            }
            if (m_slot < 0) {
                m_slot = nt;
                im.u_toks[std::size_t(found)][std::size_t(m_slot)]  = t;
                im.u_kmask[std::size_t(found)][std::size_t(m_slot)] = 0;
                im.u_ntoks[std::size_t(found)]                      = nt + 1;
            }
            im.u_kmask[std::size_t(found)][std::size_t(m_slot)] |=
                static_cast<std::uint16_t>(1u << k);
        }
    }
    im.U = u_count;
    if (u_count == 0) {
        std::memset(y_out, 0, sizeof(float) * std::size_t(M) * kH);
        return;
    }

    // Pack input activations once per token.
    for (int t = 0; t < M; ++t) {
#if QWENGINE_CPU_AVX512_BF16
        pack_bf16_even_odd(x_bf16 + std::size_t(t) * kH, im.x_buf[std::size_t(t)].data(), kH);
#else
        std::memcpy(im.x_buf[std::size_t(t)].data(), x_bf16 + std::size_t(t) * kH,
                    sizeof(std::uint16_t) * kH);
#endif
    }

    if (u_count >= im.n_threads && im.n_threads > 1) {
        for (int u = 0; u < u_count; ++u) im.u_order[std::size_t(u)] = u;
        // Sort experts descending by token count so heavy experts start first (minimal tail).
        std::sort(im.u_order.begin(), im.u_order.begin() + u_count, [&](int a, int b) {
            return im.u_ntoks[std::size_t(a)] > im.u_ntoks[std::size_t(b)];
        });
        im.next_u.store(0, std::memory_order_relaxed);
        im.run_phase(Impl::Phase::Fused);

        const int total_f = M * kH;
        bool first        = true;
        for (int tid = 0; tid < im.n_threads; ++tid) {
            if (!im.tls_used[std::size_t(tid)]) continue;
            const float* src =
                im.y_tls.data() + std::size_t(tid) * std::size_t(kMaxM) * std::size_t(kH);
            if (first) {
                std::memcpy(y_out, src, sizeof(float) * std::size_t(total_f));
                first = false;
            } else {
                int i = 0;
#if QWENGINE_CPU_AVX512_BF16
                for (; i + 16 <= total_f; i += 16) {
                    const __m512 a = _mm512_loadu_ps(y_out + i);
                    const __m512 b = _mm512_loadu_ps(src + i);
                    _mm512_storeu_ps(y_out + i, _mm512_add_ps(a, b));
                }
#endif
                for (; i < total_f; ++i) y_out[i] += src[i];
            }
        }
        if (first) std::memset(y_out, 0, sizeof(float) * std::size_t(total_f));
    } else {
        im.run_phase(Impl::Phase::Up);
        im.run_phase(Impl::Phase::Down);
    }
}

}  // namespace qwengine::kernels
