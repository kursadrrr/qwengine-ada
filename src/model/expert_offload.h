#pragma once

// Hybrid VRAM/RAM NVFP4 MoE execution manager for GPUs where all 40 expert layers (~17.3 GiB)
// do not fit simultaneously in VRAM (e.g. 16 GiB RTX 4070 Ti Super).
//
// Features:
//   1. Unified VRAM Expert Pool:
//      - During Decode/Verify (M <= 8): SoA Dynamic Hot-Expert LRU Cache reusing unmodified
//        moe_up_decode / moe_down_combine_decode kernels with zero numerical drift.
//      - During Prefill (T > 8): Double-buffered async PCIe 4.0 x16 full-layer DMA staging
//        (when pool >= 2 * 432 MiB) overlapped with GPU compute, running native moe_prefill.
//   2. Three selectable offload modes (--moe-offload auto|cache|cpu|hybrid):
//      - Cache  : GPU LRU expert cache + sync/async PCIe DMA for misses (bit-exact GPU math).
//      - Cpu    : Multi-threaded AVX-512 BF16 CPU GEMV directly from pinned DDR5 RAM.
//      - Hybrid : GPU hot-expert LRU cache (2-hit admission + async background promotion) running
//                 concurrently with 16-core AVX-512 BF16 CPU GEMV on cold misses.

#include "core/arena.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_cpu_avx512.h"
#include "qwengine/types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace qwengine::model {

inline constexpr std::uint64_t kExpertAlign = 256;
inline constexpr std::uint64_t expert_align_up(std::uint64_t v) noexcept {
    return (v + kExpertAlign - 1) & ~(kExpertAlign - 1);
}

// Shared byte layout for a contiguous 256-expert NVFP4 layer (432.00 MiB = 452,988,928 B).
struct ExpertLayerLayout {
    static constexpr std::uint64_t kAlign = kExpertAlign;
    static constexpr std::uint64_t align_up(std::uint64_t v) noexcept { return expert_align_up(v); }

    static constexpr std::uint64_t kW13CodeExp =
        std::uint64_t(2 * dims::kExpertInter) * (dims::kHidden / 2);      // 1,048,576 B (1 MiB)
    static constexpr std::uint64_t kW13ScaleExp =
        std::uint64_t(2 * dims::kExpertInter) * (dims::kHidden / 16);     // 131,072 B (128 KiB)
    static constexpr std::uint64_t kW2CodeExp =
        std::uint64_t(dims::kHidden) * (dims::kExpertInter / 2);          // 524,288 B (512 KiB)
    static constexpr std::uint64_t kW2ScaleExp =
        std::uint64_t(dims::kHidden) * (dims::kExpertInter / 16);         // 65,536 B (64 KiB)
    static constexpr std::uint64_t kExpertBytes =
        kW13CodeExp + kW13ScaleExp + kW2CodeExp + kW2ScaleExp + 3 * sizeof(float);  // 1,769,484 B

    static constexpr std::uint64_t kW13Codes  = std::uint64_t(dims::kExperts) * kW13CodeExp;
    static constexpr std::uint64_t kW13Scales = std::uint64_t(dims::kExperts) * kW13ScaleExp;
    static constexpr std::uint64_t kW2Codes   = std::uint64_t(dims::kExperts) * kW2CodeExp;
    static constexpr std::uint64_t kW2Scales  = std::uint64_t(dims::kExperts) * kW2ScaleExp;
    static constexpr std::uint64_t kFactors =
        expert_align_up(std::uint64_t(dims::kExperts) * sizeof(float));

    static constexpr std::uint64_t kOffW13Codes  = 0;
    static constexpr std::uint64_t kOffW13Scales = expert_align_up(kOffW13Codes + kW13Codes);
    static constexpr std::uint64_t kOffW13GateF  = expert_align_up(kOffW13Scales + kW13Scales);
    static constexpr std::uint64_t kOffW13UpF    = expert_align_up(kOffW13GateF + kFactors);
    static constexpr std::uint64_t kOffW2Codes   = expert_align_up(kOffW13UpF + kFactors);
    static constexpr std::uint64_t kOffW2Scales  = expert_align_up(kOffW2Codes + kW2Codes);
    static constexpr std::uint64_t kOffW2F       = expert_align_up(kOffW2Scales + kW2Scales);
    static constexpr std::uint64_t kTotal        = expert_align_up(kOffW2F + kFactors);

    static kernels::Nvfp4Experts bind(std::uint8_t* base) noexcept {
        kernels::Nvfp4Experts e{};
        e.w13             = base + kOffW13Codes;
        e.w13_scale       = base + kOffW13Scales;
        e.w13_gate_factor = reinterpret_cast<const float*>(base + kOffW13GateF);
        e.w13_up_factor   = reinterpret_cast<const float*>(base + kOffW13UpF);
        e.w2              = base + kOffW2Codes;
        e.w2_scale        = base + kOffW2Scales;
        e.w2_factor       = reinterpret_cast<const float*>(base + kOffW2F);
        return e;
    }
};

struct ExpertOffloadOptions {
    MoeOffloadMode mode         = MoeOffloadMode::Auto;
    std::uint64_t pool_bytes    = 900ull << 20;  // Unified VRAM cache / prefill staging pool
    std::int32_t cpu_threads    = 0;             // 0 = auto physical cores
    std::int32_t promote_hits   = 2;             // Hybrid mode: promote cold miss after N hits
};

struct ExpertOffloadStats {
    std::uint64_t cache_hits      = 0;
    std::uint64_t cache_misses    = 0;
    std::uint64_t cpu_experts     = 0;
    std::uint64_t gpu_experts     = 0;
    std::uint64_t promotions      = 0;
    std::uint64_t pcie_bytes      = 0;
    std::uint64_t prefill_layers  = 0;
};

class ExpertOffloadManager {
public:
    static constexpr int kMaxLayerSlots = dims::kLayers + 1;  // 40 main + 1 MTP

    // Resolves MoeOffloadMode::Auto to a concrete mode based on host AVX-512 BF16 availability.
    static MoeOffloadMode resolve_mode(MoeOffloadMode mode) noexcept;

    explicit ExpertOffloadManager(const ExpertOffloadOptions& options);
    ~ExpertOffloadManager();

    ExpertOffloadManager(const ExpertOffloadManager&)            = delete;
    ExpertOffloadManager& operator=(const ExpertOffloadManager&) = delete;

    [[nodiscard]] MoeOffloadMode mode() const noexcept { return mode_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return pool_.bytes; }
    [[nodiscard]] std::int32_t cache_slots() const noexcept { return cache_slots_; }
    [[nodiscard]] bool double_buffered_prefill() const noexcept { return double_buffered_; }
    [[nodiscard]] int cpu_threads() const noexcept {
        return cpu_exec_ ? cpu_exec_->num_threads() : 0;
    }
    [[nodiscard]] const ExpertOffloadStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

    // Invalidates the dynamic decode cache (waits for any pending async promotion first).
    void invalidate_cache();

    // Enqueues a fused zero-copy GPU->host copy of (idx, wts, x_bf16) into the mapped exchange
    // buffer (graph-capturable so per-layer offload CUDA graphs eliminate 3 separate D2H DMAs).
    void enqueue_pack_decode_inputs(const __nv_bfloat16* x_dev, std::int32_t M,
                                    const std::int32_t* idx_dev, const float* wts_dev,
                                    cudaStream_t stream,
                                    std::int32_t max_k = dims::kTopK);

    // Runs decode/verify (1 <= M <= 8) for an offloaded MoE layer.
    // `layer_slot` is 0..39 for main layers or 40 for MTP.
    // `join_aux` is invoked before reading `y_shared_dev` so shared-expert work on aux_stream
    // overlaps cleanly with CPU execution / PCIe transfers.
    // When `inputs_prepacked` is true, assumes enqueue_pack_decode_inputs() was already launched
    // on `stream` (e.g. inside a per-layer offload CUDA graph).
    void run_decode(std::int32_t layer_slot, const __nv_bfloat16* x_dev, std::int32_t M,
                    std::int32_t* idx_dev, float* wts_dev, __nv_bfloat16* act_dev,
                    const kernels::Nvfp4Experts& host_exp, float* y_shared_dev,
                    const float* inj_dev, float* X_dev, cudaStream_t stream,
                    const std::function<void()>& join_aux = {}, bool inputs_prepacked = false,
                    kernels::MoeRoutingParams routing = {});

    // Runs prefill (any T >= 1) for an offloaded MoE layer.
    // For T <= 8, routes through the decode/cache path to keep the hot LRU cache warm.
    // For T > 8, stages the layer into the unified VRAM pool (double-buffered when pool >= 864 MiB)
    // and executes unmodified kernels::moe_prefill.
    void run_prefill(std::int32_t layer_slot, const __nv_bfloat16* x_dev,
                     const float* router_logits_dev, std::int32_t router_ld, std::int32_t T,
                     const kernels::Nvfp4Experts& host_exp, const kernels::Nvfp4Experts& uva_exp,
                     float* y_shared_dev, const float* inj_dev, float* X_dev,
                     const kernels::MoePrefillWorkspace& prefill_ws,
                     const kernels::MoeDecodeWorkspace& decode_ws,
                     std::int32_t next_layer_slot, const std::uint8_t* next_host_base,
                     cudaStream_t stream, kernels::MoeRoutingParams routing = {});

private:
    struct CacheSlotMeta {
        std::int16_t layer  = -1;
        std::int16_t expert = -1;
        std::uint32_t hits  = 0;
        std::uint64_t lru   = 0;
        std::uint64_t pin   = 0;
    };

    static constexpr int kPromoRing = 4;

    struct ExchangeBuf {
        std::int32_t idx[dims::kMaxStepTokens * dims::kMaxTopK];
        float wts[dims::kMaxStepTokens * dims::kMaxTopK];
        std::int32_t gpu_idx[dims::kMaxStepTokens * dims::kMaxTopK];
        float gpu_wts[dims::kMaxStepTokens * dims::kMaxTopK];
        std::uint16_t x_bf16[dims::kMaxStepTokens * dims::kHidden];
        float y_cpu[dims::kMaxStepTokens * dims::kHidden];
        float promo_factors[kPromoRing][3];
        float batch_gf[dims::kMaxStepTokens * dims::kMaxTopK];
        float batch_uf[dims::kMaxStepTokens * dims::kMaxTopK];
        float batch_w2f[dims::kMaxStepTokens * dims::kMaxTopK];
        std::int32_t prefill_counts[kMaxLayerSlots][dims::kExperts];
    };

    struct PromoSlot {
        cudaEvent_t done        = nullptr;
        bool pending            = false;
        std::int32_t slot       = -1;
        std::int32_t layer      = -1;
        std::int32_t expert     = -1;
    };

    struct SeedCandidate {
        std::int16_t layer  = -1;
        std::int16_t expert = -1;
    };

    void wait_pending_promotion();
    void poll_pending_promotion();
    bool launch_promotion(std::int32_t layer_slot, std::int32_t expert,
                          const kernels::Nvfp4Experts& host_exp, std::uint64_t pin,
                          cudaStream_t main_stream);
    void build_rehydrate_queue();
    void pump_rehydrate_queue(std::uint64_t pin, cudaStream_t main_stream);
    bool is_expert_promoting(std::int32_t layer_slot, std::int32_t expert) const noexcept;
    int find_free_promo_ring() const noexcept;
    std::int32_t pick_victim_slot(std::uint64_t step_pin);
    void copy_expert_to_slot(std::int32_t slot, std::int32_t expert,
                             const kernels::Nvfp4Experts& host_exp, float* factor_stage,
                             cudaStream_t s);

    MoeOffloadMode mode_ = MoeOffloadMode::Cache;
    std::int32_t promote_hits_ = 2;

    DeviceBuffer pool_;
    std::int32_t cache_slots_ = 0;
    bool double_buffered_     = false;
    bool prefill_dirty_       = false;
    kernels::Nvfp4Experts cache_view_{};

    // Mutable device pointers into cache_view_ for H2D slot writes.
    std::uint8_t* cache_w13_       = nullptr;
    std::uint8_t* cache_w13_scale_ = nullptr;
    float* cache_w13_gf_           = nullptr;
    float* cache_w13_uf_           = nullptr;
    std::uint8_t* cache_w2_        = nullptr;
    std::uint8_t* cache_w2_scale_  = nullptr;
    float* cache_w2_f_             = nullptr;

    MappedHostBuffer xchg_buf_;
    ExchangeBuf* xchg_host_ = nullptr;
    ExchangeBuf* xchg_dev_  = nullptr;

    cudaStream_t transfer_stream_ = nullptr;
    cudaEvent_t main_done_        = nullptr;
    cudaEvent_t prefetch_done_[2] = {nullptr, nullptr};
    cudaEvent_t compute_done_[2]  = {nullptr, nullptr};

    // Prefill double-buffer tracking & per-layer host pointers for hot-expert re-hydration.
    std::int32_t prefetched_layer_[2] = {-1, -1};
    int prefill_toggle_               = 0;
    std::array<kernels::Nvfp4Experts, kMaxLayerSlots> host_exp_ptrs_{};
    std::array<bool, kMaxLayerSlots> prefill_counts_valid_{};

    // Decode LRU cache directory.
    std::array<std::array<std::int32_t, dims::kExperts>, kMaxLayerSlots> slot_of_{};
    std::array<std::array<std::uint16_t, dims::kExperts>, kMaxLayerSlots> freq_{};
    std::vector<CacheSlotMeta> slots_;
    std::uint64_t tick_      = 1;
    std::uint64_t step_pin_  = 1;

    // 4-deep async promotion ring + post-prefill hot-expert re-hydration queue (Hybrid mode).
    std::array<PromoSlot, kPromoRing> promo_ring_{};
    std::vector<SeedCandidate> rehydrate_queue_;
    std::size_t rehydrate_cursor_ = 0;

    std::unique_ptr<kernels::CpuMoeExecutor> cpu_exec_;
    ExpertOffloadStats stats_{};
};

}  // namespace qwengine::model
