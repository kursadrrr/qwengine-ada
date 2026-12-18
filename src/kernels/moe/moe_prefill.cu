// Prefill grouped NVFP4 MoE kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/prefill/{moe,wgemm}.cu (Apache-2.0):
//   H = 2048, I = 512, E = 256, TOPK = 8.
//   Softmax-renormalized top-8 routing, on-the-fly NVFP4 decoding into BF16 MMA tiles,
//   separate gate/up scale_2 per expert, standard SwiGLU, fused shared-expert + 4-stream GR write.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;       // 2048
constexpr int kInter   = dims::kExpertInter;  // 512
constexpr int kExperts = dims::kExperts;      // 256
constexpr int kTopK    = dims::kTopK;         // 8
constexpr int kMaxTopK = dims::kMaxTopK;      // 16

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t u) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u), __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h));
}
#endif

template <int Chunks>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

int moe_tile_rows(int T) { return T <= 512 ? 32 : 128; }

int moe_max_tiles_for(int T, int tr, int max_k = kTopK) { return kExperts + (T * max_k) / tr; }

int moe_tiles_capacity(int max_T, int max_k = kTopK) {
    return std::max(moe_max_tiles_for(std::min(max_T, 512), 32, max_k),
                    moe_max_tiles_for(max_T, 128, max_k));
}

// ------------------------------------------------------------------------------------- router

__global__ void prefill_topk_kernel(const float* __restrict__ logits, int ld, int T,
                                    int* __restrict__ idx, float* __restrict__ wts,
                                    int* __restrict__ counts) {
    const int t = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T) return;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + i * 32];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
    const float inv_sum = 1.0f / psum;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_sum;

    int sel_e[kTopK];
    float sel_w[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best = -INFINITY;
        int be = kExperts;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = lane + i * 32;
            if (p[i] > best || (p[i] == best && id < be)) {
                best = p[i];
                be = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        sel_e[k] = be;
        sel_w[k] = best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + i * 32 == be) p[i] = -INFINITY;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            idx[static_cast<std::size_t>(t) * kTopK + k] = sel_e[k];
            wts[static_cast<std::size_t>(t) * kTopK + k] = sel_w[k] * inv_w;
            atomicAdd(counts + sel_e[k], 1);
        }
    }
}

__global__ void prefill_topk_adaptive_kernel(const float* __restrict__ logits, int ld, int T,
                                             int* __restrict__ idx, float* __restrict__ wts,
                                             int* __restrict__ counts, int base_k, int boost_k,
                                             int max_k, float entropy_threshold) {
    const int t = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T) return;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    float v[8];
    float vmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane + i * 32];
        vmax = fmaxf(vmax, v[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));

    float p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(v[i] - vmax);
        psum += p[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
    const float inv_sum = 1.0f / psum;

    float h_local = 0.0f;
    const bool check_entropy = (entropy_threshold >= 0.0f && boost_k > base_k);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] *= inv_sum;
        if (check_entropy) {
            h_local -= p[i] * logf(p[i] + 1e-12f);
        }
    }
    int active_k = base_k;
    if (check_entropy) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            h_local += __shfl_xor_sync(0xffffffffu, h_local, o);
        }
        active_k = (h_local >= entropy_threshold) ? boost_k : base_k;
    }

    int sel_e[kMaxTopK];
    float sel_w[kMaxTopK];
    for (int k = 0; k < active_k; ++k) {
        float best = -INFINITY;
        int be = kExperts;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = lane + i * 32;
            if (p[i] > best || (p[i] == best && id < be)) {
                best = p[i];
                be = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
            }
        }
        sel_e[k] = be;
        sel_w[k] = best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + i * 32 == be) p[i] = -INFINITY;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < active_k; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
        const std::size_t base = static_cast<std::size_t>(t) * max_k;
        for (int k = 0; k < active_k; ++k) {
            idx[base + k] = sel_e[k];
            wts[base + k] = sel_w[k] * inv_w;
            atomicAdd(counts + sel_e[k], 1);
        }
        for (int k = active_k; k < max_k; ++k) {
            idx[base + k] = -1;
            wts[base + k] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(1024)
prefill_route_kernel(const int* __restrict__ idx, int T, int TR, int max_k, MoePrefillWorkspace w) {
    __shared__ int offs[kExperts], tile0[kExperts + 1], cursor[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int o = 0, tl = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int c = w.counts[e];
            offs[e] = o;
            tile0[e] = tl;
            o += c;
            tl += (c + TR - 1) / TR;
        }
        tile0[kExperts] = tl;
        *w.tiles_n = tl;
    }
    if (tid < kExperts) cursor[tid] = 0;
    __syncthreads();
    if (tid < kExperts) {
        const int c = w.counts[tid];
        for (int i = 0; i * TR < c; ++i) {
            w.tiles[tile0[tid] + i] = make_int4(tid, offs[tid] + i * TR, min(TR, c - i * TR), 0);
        }
    }
    for (int p = tid; p < T * max_k; p += static_cast<int>(blockDim.x)) {
        const int e = idx[p];
        if (e < 0) continue;  // skip weight-0 / inactive entropy-gated slot -> zero GEMM work!
        const int pos = offs[e] + atomicAdd(&cursor[e], 1);
        w.pair_token[pos] = p / max_k;
        w.pair_dst[pos] = p;
    }
}

// ------------------------------------------------------------------------------------- grouped GEMM

enum class Mode { Up, Down };

constexpr int TN = 128, BK = 64, AS = 3, NT = 256, KCH = BK / 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ std::uint32_t bf16x2_from_e2m1x2(std::uint32_t byte_val) {
    return nvfp4_e2m1x2_to_bf16x2(byte_val);
}
#endif

template <int K, int TM>
struct Cfg {
    static constexpr int CODE_ROW = K / 2;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK = 128;
    static constexpr int R = WK / BK;   // 2
    static constexpr int KC = K / WK;   // 16 (Up) or 4 (Down)
    static constexpr int WS = TM <= 32 ? 6 : 3;
    static_assert(R * (WS - 1) >= AS);
    static constexpr int WCODE = WK / 2;       // 64
    static constexpr int WSTRIDE = WCODE + 16; // 80
    static constexpr int W_BYTES = TN * WSTRIDE;
    static constexpr int A_BYTES = TM * BK * 2;
    static constexpr int SC_BYTES = TN * SCALE_ROW;
    static constexpr int OFF_W = AS * A_BYTES;
    static constexpr int OFF_SC = OFF_W + WS * W_BYTES;
    static constexpr int SMEM = (OFF_SC + SC_BYTES + 15) / 16 * 16;
    static_assert(K % WK == 0 && SMEM <= 101376);
};

struct GemmArgs {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* factors0 = nullptr;  // gate_factor (Up) or w2_factor (Down)
    const float* factors1 = nullptr;  // up_factor (Up) or w2_factor (Down)
    const std::uint16_t* a = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out = nullptr;
};

template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                         const unsigned (&b)[BK / 16][2][2], int lane,
                                         After&& after) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_bf16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

template <Mode MODE, int K, int TM>
__global__ void __launch_bounds__(NT, 1) wgemm_kernel(const GemmArgs g) {
    constexpr int KS = K / BK;
    constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
    using C = Cfg<K, TM>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    std::uint8_t* sc_smem = smem + C::OFF_SC;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    const std::uint16_t* arow[TM / 32];
#pragma unroll
    for (int i = 0; i < TM / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
#pragma unroll
        for (int i = 0; i < TM / 32; ++i) {
            const int r = (tid >> 3) + 32 * i, c = tid & 7;
            cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
        }
    };
    auto load_w = [&](int chunk) {
        unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
            cp_async16(ws + row * C::WSTRIDE + ch * 16,
                       code_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
    };
    auto issue = [&](int j) {
        if (j < KS) load_a(j);
        cp_commit();
    };

    for (int id = tid; id < C::SC_BYTES / 4; id += NT) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::SCALE_ROW) * static_cast<std::int64_t>(C::SCALE_ROW) +
                      (id * 4) % C::SCALE_ROW);
    }
#pragma unroll
    for (int j = 0; j < C::WS - 1; ++j)
        if (j < C::KC) load_w(j);
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);

    const int c = lane & 3;
    const float f0 = __ldg(g.factors0 + e);
    const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using ScalePair = __nv_bfloat162;
    auto scales_of = [&](int ks, ScalePair (&sc)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t s4 =
                *reinterpret_cast<const std::uint32_t*>(sc_smem + row * C::SCALE_ROW + ks * 4);
            const float2 lo = e4m3x2_to_float2(std::uint16_t(s4 & 0xffff));
            const float2 hi = e4m3x2_to_float2(std::uint16_t(s4 >> 16));
            sc[nt][0] = __float2bfloat162_rn(lo.x);
            sc[nt][1] = __float2bfloat162_rn(lo.y);
            sc[nt][2] = __float2bfloat162_rn(hi.x);
            sc[nt][3] = __float2bfloat162_rn(hi.y);
        }
    };
    // Native Blackwell/Ada NVFP4 -> BF16x2 decode without global factor (hoisted to FP32 epilogue):
    // E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, 100% exact in BF16 (8 sig bits).
    auto decode = [&](int ks, int kk, const ScalePair (&sc)[2][4], unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const int kc = (ks % C::R) * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const __nv_bfloat162 s = sc[nt][kk];
            const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + kc / 2);
            const std::uint32_t h0 = bf16x2_from_e2m1x2((wd.x >> (8 * c)) & 0xffu);
            const std::uint32_t h1 = bf16x2_from_e2m1x2((wd.y >> (8 * c)) & 0xffu);
            const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), s);
            const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), s);
            b[kk][nt][0] = *reinterpret_cast<const unsigned*>(&p0);
            b[kk][nt][1] = *reinterpret_cast<const unsigned*>(&p1);
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };
#else
    // On sm_80 (Ampere A100, no hardware FP8 cvt or HMUL2.BF16), use exact branchless ALU
    // E4M3->FP16 + hardware HMUL2.F16 + FP16->BF16x2 (100% bit-exact for all E2M1 x finite E4M3).
    using ScalePair = __half2;
    auto scales_of = [&](int ks, ScalePair (&sc)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t s4 =
                *reinterpret_cast<const std::uint32_t*>(sc_smem + row * C::SCALE_ROW + ks * 4);
            const std::uint32_t hlo = e4m3x2_to_f16x2_bits_alu(s4 & 0xffffu);
            const std::uint32_t hhi = e4m3x2_to_f16x2_bits_alu(s4 >> 16);
            const __half2 slo = *reinterpret_cast<const __half2*>(&hlo);
            const __half2 shi = *reinterpret_cast<const __half2*>(&hhi);
            sc[nt][0] = __low2half2(slo);
            sc[nt][1] = __high2half2(slo);
            sc[nt][2] = __low2half2(shi);
            sc[nt][3] = __high2half2(shi);
        }
    };
    auto decode = [&](int ks, int kk, const ScalePair (&sc)[2][4], unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const int kc = (ks % C::R) * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const __half2 s = sc[nt][kk];
            const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + kc / 2);
            const __half2 p0 = __hmul2(
                nvfp4_e2m1x2_to_half2(static_cast<std::uint8_t>((wd.x >> (8 * c)) & 0xffu)), s);
            const __half2 p1 = __hmul2(
                nvfp4_e2m1x2_to_half2(static_cast<std::uint8_t>((wd.y >> (8 * c)) & 0xffu)), s);
            const __nv_bfloat162 bf0 = __float22bfloat162_rn(__half22float2(p0));
            const __nv_bfloat162 bf1 = __float22bfloat162_rn(__half22float2(p1));
            b[kk][nt][0] = *reinterpret_cast<const unsigned*>(&bf0);
            b[kk][nt][1] = *reinterpret_cast<const unsigned*>(&bf1);
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };
#endif

    unsigned bcur[BK / 16][2][2], bnext[BK / 16][2][2];
#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<AS - 2>();
        __syncthreads();
        const int chunk = ks / C::R;
        if (ks % C::R == 0 && chunk + C::WS - 1 < C::KC) load_w(chunk + C::WS - 1);
        issue(ks + AS - 1);
        if (ks == 0) {
            ScalePair sc0[2][4];
            scales_of(0, sc0);
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) decode(0, kk, sc0, bcur);
        }
        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
        const bool more = ks + 1 < KS;
        ScalePair scn[2][4];
        if (more) scales_of(ks + 1, scn);
        auto after = [&](int kk) {
            if (more) decode(ks + 1, kk, scn, bnext);
        };
        switch (mact) {
        case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(acc, A, bcur, lane, after); break;
        case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(acc, A, bcur, lane, after); break;
        case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(acc, A, bcur, lane, after); break;
        case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(acc, A, bcur, lane, after); break;
        case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(acc, A, bcur, lane, after); break;
        case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(acc, A, bcur, lane, after); break;
        case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(acc, A, bcur, lane, after); break;
        default: mma_step<TM / 16, TM>(acc, A, bcur, lane, after); break;
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                bcur[kk][nt][0] = bnext[kk][nt][0];
                bcur[kk][nt][1] = bnext[kk][nt][1];
            }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * f0;
                const float c1 = acc[mt][nt][2 * half + 1] * f1;
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
                    g.out[static_cast<std::size_t>(pb + row) * kInter + (n0 + cl) / 2] =
                        f2bf_bits(v);
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <Mode MODE, int K, int TM>
void launch_wgemm(const GemmArgs& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = Cfg<K, TM>::SMEM;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_kernel<MODE, K, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: shared memory attribute failed");
    wgemm_kernel<MODE, K, TM><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// Combine: sum_{k=0..7} wts[t,k] * down[t,k] + y_shared[t] -> 4-stream GR write into X.
__global__ void __launch_bounds__(kHidden / 4)
prefill_combine_gr_kernel(const uint2* __restrict__ down, const float* __restrict__ wts,
                          const float* __restrict__ y_shared, const float* __restrict__ inj,
                          float* __restrict__ X) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);  // 0..511, owns channels 4c..4c+3
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const uint2 d = down[(static_cast<std::size_t>(t) * kTopK + k) * (kHidden / 4) + c];
        const float wk = wts[static_cast<std::size_t>(t) * kTopK + k];
        acc[0] = fmaf(bf_lo(d.x), wk, acc[0]);
        acc[1] = fmaf(bf_hi(d.x), wk, acc[1]);
        acc[2] = fmaf(bf_lo(d.y), wk, acc[2]);
        acc[3] = fmaf(bf_hi(d.y), wk, acc[3]);
    }
    if (y_shared != nullptr) {
        const float4 ys =
            *reinterpret_cast<const float4*>(y_shared + static_cast<std::size_t>(t) * kHidden + 4 * c);
        acc[0] += ys.x;
        acc[1] += ys.y;
        acc[2] += ys.z;
        acc[3] += ys.w;
    }
    const float4 g = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float gs[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        float4* dst = reinterpret_cast<float4*>(
            X + (static_cast<std::size_t>(t) * dims::kStreams + s) * kHidden + 4 * c);
        float4 xv = *dst;
        xv.x = fmaf(gs[s], acc[0], xv.x);
        xv.y = fmaf(gs[s], acc[1], xv.y);
        xv.z = fmaf(gs[s], acc[2], xv.z);
        xv.w = fmaf(gs[s], acc[3], xv.w);
        *dst = xv;
    }
}

__global__ void __launch_bounds__(kHidden / 4)
prefill_combine_gr_adaptive_kernel(const uint2* __restrict__ down, const float* __restrict__ wts,
                                   int max_k, const float* __restrict__ y_shared,
                                   const float* __restrict__ inj, float* __restrict__ X) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < max_k; ++k) {
        const float wk = wts[static_cast<std::size_t>(t) * max_k + k];
        if (wk == 0.0f) continue;  // skip inactive entropy-gated slot (zero HBM down read!)
        const uint2 d = down[(static_cast<std::size_t>(t) * max_k + k) * (kHidden / 4) + c];
        acc[0] = fmaf(bf_lo(d.x), wk, acc[0]);
        acc[1] = fmaf(bf_hi(d.x), wk, acc[1]);
        acc[2] = fmaf(bf_lo(d.y), wk, acc[2]);
        acc[3] = fmaf(bf_hi(d.y), wk, acc[3]);
    }
    if (y_shared != nullptr) {
        const float4 ys =
            *reinterpret_cast<const float4*>(y_shared + static_cast<std::size_t>(t) * kHidden + 4 * c);
        acc[0] += ys.x;
        acc[1] += ys.y;
        acc[2] += ys.z;
        acc[3] += ys.w;
    }
    const float4 g = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float gs[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        float4* dst = reinterpret_cast<float4*>(
            X + (static_cast<std::size_t>(t) * dims::kStreams + s) * kHidden + 4 * c);
        float4 xv = *dst;
        xv.x = fmaf(gs[s], acc[0], xv.x);
        xv.y = fmaf(gs[s], acc[1], xv.y);
        xv.z = fmaf(gs[s], acc[2], xv.z);
        xv.w = fmaf(gs[s], acc[3], xv.w);
        *dst = xv;
    }
}

void validate_prefill_routing(const MoeRoutingParams& r) {
    if (r.base_k < 1 || r.base_k > kMaxTopK) {
        throw std::invalid_argument("moe_prefill: base_k must be in 1..16");
    }
    if (r.boost_k < 1 || r.boost_k > kMaxTopK) {
        throw std::invalid_argument("moe_prefill: boost_k must be in 1..16");
    }
    if (r.entropy_threshold >= 0.0f && r.boost_k < r.base_k) {
        throw std::invalid_argument("moe_prefill: entropy boost_k must be >= base_k");
    }
}

}  // namespace

constexpr std::int32_t kMaxMoePrefillSlice = 4096;

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens, std::int32_t max_top_k) {
    if (max_tokens <= 0) return 0;
    max_top_k = std::clamp<std::int32_t>(max_top_k, kTopK, kMaxTopK);
    max_tokens = std::min(max_tokens, kMaxMoePrefillSlice);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(max_top_k);
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens, max_top_k));
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // idx
    off = align_up<256>(off + sizeof(float) * pairs);                        // wts
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);              // counts
    off = align_up<256>(off + sizeof(std::int32_t));                         // tiles_n
    off = align_up<256>(off + sizeof(int4) * tiles);                         // tiles
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_token
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_dst
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);       // act
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kHidden);      // down
    return off;
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens,
                                               std::int32_t max_top_k) {
    max_top_k = std::clamp<std::int32_t>(max_top_k, kTopK, kMaxTopK);
    max_tokens = std::min(max_tokens, kMaxMoePrefillSlice);
    auto* p = static_cast<std::uint8_t*>(base);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(max_top_k);
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens, max_top_k));
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * pairs);
    ws.counts = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);
    ws.tiles_n = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.tiles = reinterpret_cast<int4*>(p + off);
    off = align_up<256>(off + sizeof(int4) * tiles);
    ws.pair_token = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.pair_dst = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);
    ws.down = reinterpret_cast<__nv_bfloat16*>(p + off);
    ws.max_pairs = static_cast<std::int32_t>(pairs);
    ws.max_tiles = static_cast<std::int32_t>(tiles);
    return ws;
}

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 MoeRoutingParams routing) {
    if (T <= 0) return;
    validate_prefill_routing(routing);
    const int max_k = int(routing.max_k());
    std::int32_t slice_cap = kMaxMoePrefillSlice;
    if (ws.max_pairs > 0) {
        slice_cap = std::min<std::int32_t>(slice_cap, std::max<std::int32_t>(1, ws.max_pairs / max_k));
    }
    if (ws.max_tiles > 0) {
        const std::int32_t target_T = std::min(T, slice_cap);
        if (moe_max_tiles_for(target_T, moe_tile_rows(target_T), max_k) > ws.max_tiles) {
            const int tr = moe_tile_rows(target_T);
            std::int32_t tile_cap =
                (ws.max_tiles > kExperts)
                    ? std::max<std::int32_t>(1, ((ws.max_tiles - kExperts) * tr) / max_k)
                    : 1;
            if (tr == 128 && tile_cap <= 512) {
                tile_cap = (ws.max_tiles > kExperts)
                               ? std::max<std::int32_t>(1, ((ws.max_tiles - kExperts) * 32) / max_k)
                               : 1;
            }
            slice_cap = std::min(slice_cap, tile_cap);
        }
        while (slice_cap > 1 &&
               moe_max_tiles_for(slice_cap, moe_tile_rows(slice_cap), max_k) > ws.max_tiles) {
            slice_cap /= 2;
        }
    }
    if (T > slice_cap) {
        for (std::int32_t off = 0; off < T; off += slice_cap) {
            const std::int32_t n = std::min(slice_cap, T - off);
            moe_prefill(x + std::size_t(off) * kHidden,
                        router_logits + std::size_t(off) * std::size_t(router_ld), router_ld, n,
                        experts, y_shared ? (y_shared + std::size_t(off) * kHidden) : nullptr,
                        inj + std::size_t(off) * dims::kStreams,
                        X + std::size_t(off) * dims::kStreamHidden, ws, stream, routing);
        }
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kExperts, stream));
    if (routing.is_default_top8()) {
        prefill_topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(router_logits, router_ld, T, ws.idx,
                                                             ws.wts, ws.counts);
    } else {
        prefill_topk_adaptive_kernel<<<(T + 7) / 8, 256, 0, stream>>>(
            router_logits, router_ld, T, ws.idx, ws.wts, ws.counts, int(routing.base_k),
            int(routing.boost_k), max_k, routing.entropy_threshold);
    }
    CUDA_CHECK(cudaGetLastError());
    const int tm = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm, max_k);
    prefill_route_kernel<<<1, 1024, 0, stream>>>(ws.idx, T, tm, max_k, ws);
    CUDA_CHECK(cudaGetLastError());

    GemmArgs up_args;
    up_args.codes = experts.w13;
    up_args.scales = experts.w13_scale;
    up_args.factors0 = experts.w13_gate_factor;
    up_args.factors1 = experts.w13_up_factor;
    up_args.a = reinterpret_cast<const std::uint16_t*>(x);
    up_args.w = ws;
    up_args.out = reinterpret_cast<std::uint16_t*>(ws.act);
    if (tm == 32) {
        launch_wgemm<Mode::Up, kHidden, 32>(up_args, (2 * kInter / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Up, kHidden, 128>(up_args, (2 * kInter / TN) * max_tiles, stream);
    }

    GemmArgs dn_args;
    dn_args.codes = experts.w2;
    dn_args.scales = experts.w2_scale;
    dn_args.factors0 = experts.w2_factor;
    dn_args.factors1 = experts.w2_factor;
    dn_args.a = reinterpret_cast<const std::uint16_t*>(ws.act);
    dn_args.w = ws;
    dn_args.out = reinterpret_cast<std::uint16_t*>(ws.down);
    if (tm == 32) {
        launch_wgemm<Mode::Down, kInter, 32>(dn_args, (kHidden / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Down, kInter, 128>(dn_args, (kHidden / TN) * max_tiles, stream);
    }

    if (routing.is_default_top8()) {
        prefill_combine_gr_kernel<<<T, kHidden / 4, 0, stream>>>(
            reinterpret_cast<const uint2*>(ws.down), ws.wts, y_shared, inj, X);
    } else {
        prefill_combine_gr_adaptive_kernel<<<T, kHidden / 4, 0, stream>>>(
            reinterpret_cast<const uint2*>(ws.down), ws.wts, max_k, y_shared, inj, X);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
