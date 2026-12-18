#include "model/expert_offload.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int kH       = dims::kHidden;
constexpr int kTopK    = dims::kTopK;
constexpr int kMaxTopK = dims::kMaxTopK;
constexpr int kMaxM    = dims::kMaxStepTokens;

// Fused GPU->host zero-copy packer: writes idx[M*max_k], wts[M*max_k], and x_bf16[M*2048] directly
// into the CUDA-mapped pinned ExchangeBuf in a single kernel launch.
__global__ void pack_offload_xchg_kernel(const std::int32_t* __restrict__ idx_dev,
                                         const float* __restrict__ wts_dev,
                                         const __nv_bfloat16* __restrict__ x_dev,
                                         std::int32_t* __restrict__ idx_out,
                                         float* __restrict__ wts_out,
                                         std::uint16_t* __restrict__ x_out, int M, int max_k) {
    const int tid    = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                       static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    const int nslots = M * max_k;
    if (tid < nslots) {
        idx_out[tid] = idx_dev[tid];
        wts_out[tid] = wts_dev[tid];
    }
    const int n_vec4 = (M * kH) / 8;  // 8 bf16 = 16 B = uint4
    const auto* src4 = reinterpret_cast<const uint4*>(x_dev);
    auto* dst4       = reinterpret_cast<uint4*>(x_out);
    for (int i = tid; i < n_vec4; i += stride) {
        dst4[i] = src4[i];
    }
}

// Fused CPU routed output + shared expert + 4-stream GR residual write:
//   acc = y_cpu[t][c] + (y_shared ? y_shared[t][c] : 0)
//   X[t][s][c] += inj[t][s] * acc
__global__ void moe_combine_cpu_gr_kernel(const float* __restrict__ y_cpu,
                                          const float* __restrict__ y_shared,
                                          const float* __restrict__ inj, float* __restrict__ X,
                                          int M) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (t >= M || c >= kH) return;
    float acc = y_cpu[static_cast<std::size_t>(t) * kH + c];
    if (y_shared != nullptr) {
        acc += y_shared[static_cast<std::size_t>(t) * kH + c];
    }
    const float4 g  = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    float* xbase    = X + static_cast<std::size_t>(t) * dims::kStreamHidden + c;
    xbase[0 * kH]   = fmaf(g.x, acc, xbase[0 * kH]);
    xbase[1 * kH]   = fmaf(g.y, acc, xbase[1 * kH]);
    xbase[2 * kH]   = fmaf(g.z, acc, xbase[2 * kH]);
    xbase[3 * kH]   = fmaf(g.w, acc, xbase[3 * kH]);
}

std::uint64_t bytes_for_slots(std::int32_t slots) noexcept {
    const std::uint64_t s = static_cast<std::uint64_t>(std::max(slots, 0));
    std::uint64_t off     = 0;
    off = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW13CodeExp);
    off = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW13ScaleExp);
    off = ExpertLayerLayout::align_up(off + s * sizeof(float));
    off = ExpertLayerLayout::align_up(off + s * sizeof(float));
    off = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW2CodeExp);
    off = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW2ScaleExp);
    off = ExpertLayerLayout::align_up(off + s * sizeof(float));
    return off;
}

std::int32_t max_slots_in_bytes(std::uint64_t bytes) noexcept {
    constexpr std::uint64_t kSlotBytes = ExpertLayerLayout::kExpertBytes;
    const std::uint64_t upper          = bytes / kSlotBytes;
    std::int32_t s = static_cast<std::int32_t>(std::min<std::uint64_t>(
        upper, static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())));
    while (s > 0 && bytes_for_slots(s) > bytes) {
        --s;
    }
    return s;
}

}  // namespace

MoeOffloadMode ExpertOffloadManager::resolve_mode(MoeOffloadMode mode) noexcept {
    if (mode != MoeOffloadMode::Auto) return mode;
    return kernels::cpu_moe_has_avx512_bf16() ? MoeOffloadMode::Hybrid : MoeOffloadMode::Cache;
}

ExpertOffloadManager::ExpertOffloadManager(const ExpertOffloadOptions& options)
    : mode_(resolve_mode(options.mode)), promote_hits_(std::max(1, options.promote_hits)) {
    std::uint64_t pool_bytes = options.pool_bytes;
    // Cache mode needs at least kMaxM * kMaxTopK (128) slots (~216 MiB) so a full M=8 verify batch
    // with up to top-16 routing never self-evicts.
    const std::uint64_t kMinCacheBytes = bytes_for_slots(kMaxM * kMaxTopK);
    if (mode_ == MoeOffloadMode::Cache && pool_bytes < kMinCacheBytes) {
        pool_bytes = kMinCacheBytes;
    }

    if (pool_bytes > 0) {
        pool_            = DeviceBuffer(static_cast<std::size_t>(pool_bytes));
        cache_slots_     = max_slots_in_bytes(pool_.bytes);
        double_buffered_ = pool_.bytes >= 2 * ExpertLayerLayout::kTotal;

        if (cache_slots_ > 0) {
            auto* base        = static_cast<std::uint8_t*>(pool_.p);
            const std::uint64_t s = static_cast<std::uint64_t>(cache_slots_);
            std::uint64_t off = 0;
            cache_w13_        = base + off;
            off               = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW13CodeExp);
            cache_w13_scale_  = base + off;
            off               = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW13ScaleExp);
            cache_w13_gf_     = reinterpret_cast<float*>(base + off);
            off               = ExpertLayerLayout::align_up(off + s * sizeof(float));
            cache_w13_uf_     = reinterpret_cast<float*>(base + off);
            off               = ExpertLayerLayout::align_up(off + s * sizeof(float));
            cache_w2_         = base + off;
            off               = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW2CodeExp);
            cache_w2_scale_   = base + off;
            off               = ExpertLayerLayout::align_up(off + s * ExpertLayerLayout::kW2ScaleExp);
            cache_w2_f_       = reinterpret_cast<float*>(base + off);

            cache_view_.w13             = cache_w13_;
            cache_view_.w13_scale       = cache_w13_scale_;
            cache_view_.w13_gate_factor = cache_w13_gf_;
            cache_view_.w13_up_factor   = cache_w13_uf_;
            cache_view_.w2              = cache_w2_;
            cache_view_.w2_scale        = cache_w2_scale_;
            cache_view_.w2_factor       = cache_w2_f_;
            slots_.resize(std::size_t(cache_slots_));
        }
    }

    xchg_buf_  = MappedHostBuffer(sizeof(ExchangeBuf));
    xchg_host_ = static_cast<ExchangeBuf*>(xchg_buf_.data());
    xchg_dev_  = static_cast<ExchangeBuf*>(xchg_buf_.device_ptr());

    CUDA_CHECK(cudaStreamCreateWithFlags(&transfer_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&main_done_, cudaEventDisableTiming));
    for (auto& pr : promo_ring_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&pr.done, cudaEventDisableTiming));
    }
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_done_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&compute_done_[i], cudaEventDisableTiming));
    }

    for (auto& row : slot_of_) row.fill(-1);
    for (auto& row : freq_) row.fill(0);
    prefill_counts_valid_.fill(false);

    if (mode_ == MoeOffloadMode::Cpu || mode_ == MoeOffloadMode::Hybrid) {
        cpu_exec_ = std::make_unique<kernels::CpuMoeExecutor>(options.cpu_threads,
                                                              /*pin_physical_cores=*/true);
    }

    spdlog::info(
        "MoE offload ready: mode={} (avx512_bf16={}), pool={:.0f} MiB ({} expert slots, prefill={}), cpu_threads={}",
        moe_offload_mode_name(mode_), kernels::cpu_moe_has_avx512_bf16() ? "yes" : "no",
        double(pool_.bytes) / double(1 << 20), cache_slots_,
        double_buffered_ ? "double-buf DMA"
                         : (pool_.bytes >= ExpertLayerLayout::kTotal ? "single-buf DMA" : "UVA"),
        cpu_threads());
}

ExpertOffloadManager::~ExpertOffloadManager() {
    if (transfer_stream_) {
        cudaStreamSynchronize(transfer_stream_);
        cudaStreamDestroy(transfer_stream_);
    }
    if (main_done_) cudaEventDestroy(main_done_);
    for (auto& pr : promo_ring_) {
        if (pr.done) cudaEventDestroy(pr.done);
    }
    for (int i = 0; i < 2; ++i) {
        if (prefetch_done_[i]) cudaEventDestroy(prefetch_done_[i]);
        if (compute_done_[i]) cudaEventDestroy(compute_done_[i]);
    }
}

bool ExpertOffloadManager::is_expert_promoting(std::int32_t layer_slot,
                                               std::int32_t expert) const noexcept {
    for (const auto& pr : promo_ring_) {
        if (pr.pending && pr.layer == layer_slot && pr.expert == expert) return true;
    }
    return false;
}

int ExpertOffloadManager::find_free_promo_ring() const noexcept {
    for (int i = 0; i < kPromoRing; ++i) {
        if (!promo_ring_[std::size_t(i)].pending) return i;
    }
    return -1;
}

void ExpertOffloadManager::wait_pending_promotion() {
    for (auto& pr : promo_ring_) {
        if (!pr.pending) continue;
        CUDA_CHECK(cudaEventSynchronize(pr.done));
        if (pr.slot >= 0 && pr.layer >= 0 && pr.expert >= 0) {
            slot_of_[std::size_t(pr.layer)][std::size_t(pr.expert)] = pr.slot;
            CacheSlotMeta& meta = slots_[std::size_t(pr.slot)];
            meta.layer          = static_cast<std::int16_t>(pr.layer);
            meta.expert         = static_cast<std::int16_t>(pr.expert);
            meta.hits           = 2;
            meta.lru            = ++tick_;
        }
        pr.pending = false;
        pr.slot    = -1;
        pr.layer   = -1;
        pr.expert  = -1;
    }
}

void ExpertOffloadManager::poll_pending_promotion() {
    for (auto& pr : promo_ring_) {
        if (!pr.pending) continue;
        const cudaError_t q = cudaEventQuery(pr.done);
        if (q == cudaSuccess) {
            if (pr.slot >= 0 && pr.layer >= 0 && pr.expert >= 0) {
                slot_of_[std::size_t(pr.layer)][std::size_t(pr.expert)] = pr.slot;
                CacheSlotMeta& meta = slots_[std::size_t(pr.slot)];
                meta.layer          = static_cast<std::int16_t>(pr.layer);
                meta.expert         = static_cast<std::int16_t>(pr.expert);
                meta.hits           = 2;
                meta.lru            = ++tick_;
            }
            pr.pending = false;
            pr.slot    = -1;
            pr.layer   = -1;
            pr.expert  = -1;
        } else if (q != cudaErrorNotReady) {
            CUDA_CHECK(q);
        }
    }
}

void ExpertOffloadManager::invalidate_cache() {
    wait_pending_promotion();
    for (auto& row : slot_of_) row.fill(-1);
    for (auto& s : slots_) {
        s.layer  = -1;
        s.expert = -1;
        s.hits   = 0;
        s.lru    = 0;
        s.pin    = 0;
    }
    prefetched_layer_[0] = -1;
    prefetched_layer_[1] = -1;
    prefill_dirty_       = false;
    rehydrate_queue_.clear();
    rehydrate_cursor_ = 0;
}

std::int32_t ExpertOffloadManager::pick_victim_slot(std::uint64_t pin_id) {
    // Frequency-aware LFU-LRU eviction: evict slot with highest age/(1+min(hits,32))
    // so hot recurring MoE experts stay VRAM-resident instead of being thrashed by 1-hit bursts.
    std::int32_t best_slot      = -1;
    std::uint64_t best_priority = 0;
    std::uint64_t best_lru      = std::numeric_limits<std::uint64_t>::max();
    for (std::int32_t s = 0; s < cache_slots_; ++s) {
        bool in_flight = false;
        for (const auto& pr : promo_ring_) {
            if (pr.pending && pr.slot == s) {
                in_flight = true;
                break;
            }
        }
        if (in_flight) continue;
        const CacheSlotMeta& m = slots_[std::size_t(s)];
        if (m.pin == pin_id) continue;
        if (m.layer < 0) return s;  // empty slot
        const std::uint64_t age   = (tick_ > m.lru) ? (tick_ - m.lru) : 0;
        const std::uint64_t boost = static_cast<std::uint64_t>(std::min<std::uint32_t>(m.hits, 32u));
        const std::uint64_t prio  = (age * 64ull) / (1ull + boost);
        if (best_slot < 0 || prio > best_priority || (prio == best_priority && m.lru < best_lru)) {
            best_priority = prio;
            best_lru      = m.lru;
            best_slot     = s;
        }
    }
    return best_slot;
}

bool ExpertOffloadManager::launch_promotion(std::int32_t layer_slot, std::int32_t expert,
                                            const kernels::Nvfp4Experts& host_exp,
                                            std::uint64_t pin, cudaStream_t main_stream) {
    if (cache_slots_ <= 0 || layer_slot < 0 || expert < 0 || !host_exp.w13) return false;
    if (slot_of_[std::size_t(layer_slot)][std::size_t(expert)] >= 0) return false;
    if (is_expert_promoting(layer_slot, expert)) return false;
    const int ring_idx = find_free_promo_ring();
    if (ring_idx < 0) return false;

    const std::int32_t victim = pick_victim_slot(pin);
    if (victim < 0) return false;
    CacheSlotMeta& meta       = slots_[std::size_t(victim)];
    const bool was_occupied   = (meta.layer >= 0 && meta.expert >= 0);
    if (was_occupied) {
        slot_of_[std::size_t(meta.layer)][std::size_t(meta.expert)] = -1;
    }
    meta.layer  = -1;
    meta.expert = -1;
    meta.pin    = 0;

    if (was_occupied && main_stream) {
        CUDA_CHECK(cudaEventRecord(main_done_, main_stream));
        CUDA_CHECK(cudaStreamWaitEvent(transfer_stream_, main_done_, 0));
    }
    copy_expert_to_slot(victim, expert, host_exp, xchg_host_->promo_factors[ring_idx],
                        transfer_stream_);
    PromoSlot& pr = promo_ring_[std::size_t(ring_idx)];
    CUDA_CHECK(cudaEventRecord(pr.done, transfer_stream_));
    pr.pending = true;
    pr.slot    = victim;
    pr.layer   = layer_slot;
    pr.expert  = expert;
    ++stats_.promotions;
    return true;
}

void ExpertOffloadManager::build_rehydrate_queue() {
    rehydrate_queue_.clear();
    rehydrate_cursor_ = 0;
    if (mode_ != MoeOffloadMode::Hybrid || cache_slots_ <= 0) return;

    // Collect active offloaded layers and merge the latest prefill routing histograms into freq_.
    std::vector<int> active_layers;
    std::vector<std::vector<std::pair<std::uint32_t, std::int16_t>>> per_layer;
    for (int l = 0; l < kMaxLayerSlots; ++l) {
        if (!host_exp_ptrs_[std::size_t(l)].w13) continue;
        auto& lf = freq_[std::size_t(l)];
        if (prefill_counts_valid_[std::size_t(l)]) {
            const auto& pc = xchg_host_->prefill_counts[l];
            for (int e = 0; e < dims::kExperts; ++e) {
                const std::uint32_t decayed = lf[std::size_t(e)] >> 1;
                const std::uint32_t added   = static_cast<std::uint32_t>(std::clamp(pc[e], 0, 512));
                lf[std::size_t(e)] =
                    static_cast<std::uint16_t>(std::min<std::uint32_t>(65535u, decayed + added));
            }
            prefill_counts_valid_[std::size_t(l)] = false;
        }
        std::vector<std::pair<std::uint32_t, std::int16_t>> ranked;
        ranked.reserve(64);
        for (int e = 0; e < dims::kExperts; ++e) {
            if (lf[std::size_t(e)] > 0) {
                ranked.emplace_back(lf[std::size_t(e)], static_cast<std::int16_t>(e));
            }
        }
        if (ranked.empty()) continue;
        std::sort(ranked.begin(), ranked.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        active_layers.push_back(l);
        per_layer.push_back(std::move(ranked));
    }
    if (active_layers.empty()) return;

    // Round-robin rank 0 of every offloaded layer, then rank 1, ..., up to cache_slots_ so every
    // offloaded layer immediately receives its hottest Zipfian experts in balanced order.
    rehydrate_queue_.reserve(std::size_t(cache_slots_));
    std::size_t rank = 0;
    while (static_cast<std::int32_t>(rehydrate_queue_.size()) < cache_slots_) {
        bool any = false;
        for (std::size_t i = 0; i < active_layers.size(); ++i) {
            if (rank < per_layer[i].size()) {
                rehydrate_queue_.push_back(
                    SeedCandidate{static_cast<std::int16_t>(active_layers[i]),
                                  per_layer[i][rank].second});
                any = true;
                if (static_cast<std::int32_t>(rehydrate_queue_.size()) >= cache_slots_) break;
            }
        }
        if (!any) break;
        ++rank;
    }
}

void ExpertOffloadManager::pump_rehydrate_queue(std::uint64_t pin, cudaStream_t main_stream) {
    while (rehydrate_cursor_ < rehydrate_queue_.size() && find_free_promo_ring() >= 0) {
        const SeedCandidate cand = rehydrate_queue_[rehydrate_cursor_];
        const auto& hexp         = host_exp_ptrs_[std::size_t(cand.layer)];
        if (!hexp.w13 ||
            slot_of_[std::size_t(cand.layer)][std::size_t(cand.expert)] >= 0 ||
            is_expert_promoting(cand.layer, cand.expert)) {
            ++rehydrate_cursor_;
            continue;
        }
        // Only sync transfer_stream_ with main_stream when writing into an occupied slot;
        // empty slots have zero GPU readers.
        if (!launch_promotion(cand.layer, cand.expert, hexp, pin, main_stream)) {
            break;
        }
        ++rehydrate_cursor_;
    }
}

void ExpertOffloadManager::enqueue_pack_decode_inputs(const __nv_bfloat16* x_dev, std::int32_t M,
                                                      const std::int32_t* idx_dev,
                                                      const float* wts_dev, cudaStream_t stream,
                                                      std::int32_t max_k) {
    // 8 blocks * 256 threads = 2048 threads = exact 1-to-1 copy for M=8 (2048 uint4 = 32 KiB).
    pack_offload_xchg_kernel<<<8, 256, 0, stream>>>(idx_dev, wts_dev, x_dev, xchg_dev_->idx,
                                                    xchg_dev_->wts, xchg_dev_->x_bf16, M, max_k);
    CUDA_CHECK(cudaGetLastError());
}

void ExpertOffloadManager::copy_expert_to_slot(std::int32_t slot, std::int32_t expert,
                                               const kernels::Nvfp4Experts& host_exp,
                                               float* factor_stage, cudaStream_t s) {
    const std::uint64_t su = static_cast<std::uint64_t>(slot);
    const std::uint64_t eu = static_cast<std::uint64_t>(expert);
    CUDA_CHECK(cudaMemcpyAsync(cache_w13_ + su * ExpertLayerLayout::kW13CodeExp,
                               host_exp.w13 + eu * ExpertLayerLayout::kW13CodeExp,
                               ExpertLayerLayout::kW13CodeExp, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(cache_w13_scale_ + su * ExpertLayerLayout::kW13ScaleExp,
                               host_exp.w13_scale + eu * ExpertLayerLayout::kW13ScaleExp,
                               ExpertLayerLayout::kW13ScaleExp, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(cache_w2_ + su * ExpertLayerLayout::kW2CodeExp,
                               host_exp.w2 + eu * ExpertLayerLayout::kW2CodeExp,
                               ExpertLayerLayout::kW2CodeExp, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(cache_w2_scale_ + su * ExpertLayerLayout::kW2ScaleExp,
                               host_exp.w2_scale + eu * ExpertLayerLayout::kW2ScaleExp,
                               ExpertLayerLayout::kW2ScaleExp, cudaMemcpyHostToDevice, s));
    factor_stage[0] = host_exp.w13_gate_factor[eu];
    factor_stage[1] = host_exp.w13_up_factor[eu];
    factor_stage[2] = host_exp.w2_factor[eu];
    CUDA_CHECK(cudaMemcpyAsync(cache_w13_gf_ + su, factor_stage + 0, sizeof(float),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(cache_w13_uf_ + su, factor_stage + 1, sizeof(float),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(cache_w2_f_ + su, factor_stage + 2, sizeof(float),
                               cudaMemcpyHostToDevice, s));
    stats_.pcie_bytes += ExpertLayerLayout::kExpertBytes;
}

void ExpertOffloadManager::run_decode(std::int32_t layer_slot, const __nv_bfloat16* x_dev,
                                      std::int32_t M, std::int32_t* idx_dev, float* wts_dev,
                                      __nv_bfloat16* act_dev, const kernels::Nvfp4Experts& host_exp,
                                      float* y_shared_dev, const float* inj_dev, float* X_dev,
                                      cudaStream_t stream,
                                      const std::function<void()>& join_aux,
                                      bool inputs_prepacked,
                                      kernels::MoeRoutingParams routing) {
    if (layer_slot < 0 || layer_slot >= kMaxLayerSlots) {
        throw std::out_of_range("ExpertOffloadManager::run_decode: invalid layer_slot");
    }
    if (M <= 0 || M > kMaxM) {
        throw std::invalid_argument("ExpertOffloadManager::run_decode: M must be in 1..8");
    }
    host_exp_ptrs_[std::size_t(layer_slot)] = host_exp;

    // If a previous T>96 prefill overwrote pool_ with raw layer staging, clear cache directory
    // and immediately seed the 4-deep async re-hydration queue from prefill+history frequencies.
    if (prefill_dirty_) {
        CUDA_CHECK(cudaStreamSynchronize(transfer_stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        invalidate_cache();
        build_rehydrate_queue();
    }
    poll_pending_promotion();

    const int max_k  = int(routing.max_k());
    const int nslots = M * max_k;

    // ------------------------------------------------------------------------- CPU-only mode
    if (mode_ == MoeOffloadMode::Cpu || (mode_ == MoeOffloadMode::Hybrid && cache_slots_ <= 0)) {
        if (!inputs_prepacked) {
            enqueue_pack_decode_inputs(x_dev, M, idx_dev, wts_dev, stream, max_k);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        cpu_exec_->eval_decode(xchg_host_->x_bf16, M, xchg_host_->idx, xchg_host_->wts, host_exp,
                               xchg_host_->y_cpu, max_k);
        stats_.cpu_experts += static_cast<std::uint64_t>(nslots);

        if (join_aux) join_aux();
        moe_combine_cpu_gr_kernel<<<dim3(kH / 256, static_cast<unsigned>(M)), 256, 0, stream>>>(
            xchg_dev_->y_cpu, y_shared_dev, inj_dev, X_dev, M);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // ------------------------------------------------------------------------- Cache-only mode
    if (mode_ == MoeOffloadMode::Cache) {
        if (!inputs_prepacked) {
            CUDA_CHECK(cudaMemcpyAsync(xchg_host_->idx, idx_dev,
                                       sizeof(std::int32_t) * std::size_t(nslots),
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const std::uint64_t pin = ++step_pin_;
        auto& lslots = slot_of_[std::size_t(layer_slot)];

        // First pass: pin existing cache hits so misses cannot evict them.
        for (int i = 0; i < nslots; ++i) {
            const std::int32_t e = xchg_host_->idx[i];
            if (e < 0) continue;
            const std::int32_t sl = lslots[std::size_t(e)];
            if (sl >= 0) {
                auto& sm = slots_[std::size_t(sl)];
                sm.pin   = pin;
                sm.lru   = ++tick_;
                if (sm.hits < 64u) ++sm.hits;
            }
        }

        // Second pass: resolve misses via DMA into victim slots.
        int miss_f_idx = 0;
        for (int i = 0; i < nslots; ++i) {
            const std::int32_t e = xchg_host_->idx[i];
            if (e < 0) {
                xchg_host_->gpu_idx[i] = -1;
                continue;
            }
            std::int32_t sl      = lslots[std::size_t(e)];
            if (sl >= 0) {
                ++stats_.cache_hits;
            } else {
                ++stats_.cache_misses;
                sl = pick_victim_slot(pin);
                if (sl < 0) {
                    throw std::runtime_error(
                        "ExpertOffloadManager: no unpinned cache slot available");
                }
                CacheSlotMeta& meta = slots_[std::size_t(sl)];
                if (meta.layer >= 0 && meta.expert >= 0) {
                    slot_of_[std::size_t(meta.layer)][std::size_t(meta.expert)] = -1;
                }
                meta.layer  = static_cast<std::int16_t>(layer_slot);
                meta.expert = static_cast<std::int16_t>(e);
                meta.hits   = 1;
                meta.pin    = pin;
                meta.lru    = ++tick_;
                lslots[std::size_t(e)] = sl;

                // Use per-miss slots in batch factor staging to avoid overwrite before H2D finishes.
                const int fi = miss_f_idx++;
                xchg_host_->batch_gf[fi]  = host_exp.w13_gate_factor[e];
                xchg_host_->batch_uf[fi]  = host_exp.w13_up_factor[e];
                xchg_host_->batch_w2f[fi] = host_exp.w2_factor[e];
                const std::uint64_t su    = static_cast<std::uint64_t>(sl);
                const std::uint64_t eu    = static_cast<std::uint64_t>(e);
                CUDA_CHECK(cudaMemcpyAsync(cache_w13_ + su * ExpertLayerLayout::kW13CodeExp,
                                           host_exp.w13 + eu * ExpertLayerLayout::kW13CodeExp,
                                           ExpertLayerLayout::kW13CodeExp, cudaMemcpyHostToDevice,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(cache_w13_scale_ + su * ExpertLayerLayout::kW13ScaleExp,
                                           host_exp.w13_scale + eu * ExpertLayerLayout::kW13ScaleExp,
                                           ExpertLayerLayout::kW13ScaleExp, cudaMemcpyHostToDevice,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(cache_w2_ + su * ExpertLayerLayout::kW2CodeExp,
                                           host_exp.w2 + eu * ExpertLayerLayout::kW2CodeExp,
                                           ExpertLayerLayout::kW2CodeExp, cudaMemcpyHostToDevice,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(cache_w2_scale_ + su * ExpertLayerLayout::kW2ScaleExp,
                                           host_exp.w2_scale + eu * ExpertLayerLayout::kW2ScaleExp,
                                           ExpertLayerLayout::kW2ScaleExp, cudaMemcpyHostToDevice,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(cache_w13_gf_ + su, xchg_host_->batch_gf + fi,
                                           sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(cache_w13_uf_ + su, xchg_host_->batch_uf + fi,
                                           sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(cache_w2_f_ + su, xchg_host_->batch_w2f + fi,
                                           sizeof(float), cudaMemcpyHostToDevice, stream));
                stats_.pcie_bytes += ExpertLayerLayout::kExpertBytes;
            }
            xchg_host_->gpu_idx[i] = sl;
            ++stats_.gpu_experts;
        }

        kernels::moe_up_decode(x_dev, M, xchg_dev_->gpu_idx, cache_view_, act_dev, /*pdl=*/false,
                               stream, routing);
        if (join_aux) join_aux();
        kernels::moe_down_combine_decode(act_dev, M, xchg_dev_->gpu_idx, wts_dev, cache_view_,
                                         y_shared_dev, inj_dev, X_dev, /*pdl=*/false, stream,
                                         routing);
        return;
    }

    // ------------------------------------------------------------------------- Hybrid mode
    // Partition slots into GPU cache hits (run on RTX 4070 Ti Super at 672 GB/s, BOTH up AND down
    // fully overlapped with CPU!) and cold misses (run in parallel on Ryzen 9 7950X3D AVX-512 BF16
    // cores, while a 4-deep async DMA ring promotes hot misses & post-prefill seeds on transfer_stream_).
    if (!inputs_prepacked) {
        enqueue_pack_decode_inputs(x_dev, M, idx_dev, wts_dev, stream, max_k);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const std::uint64_t pin = ++step_pin_;
    auto& lslots = slot_of_[std::size_t(layer_slot)];
    auto& lfreq  = freq_[std::size_t(layer_slot)];

    std::int32_t cpu_idx[kMaxM * kMaxTopK];
    std::int32_t first_hit_slot = -1;
    int gpu_hit_count           = 0;
    int cpu_miss_count          = 0;
    std::int32_t promo_cand     = -1;
    std::uint16_t promo_cand_f  = 0;

    for (int i = 0; i < nslots; ++i) {
        const std::int32_t e = xchg_host_->idx[i];
        if (e < 0) {
            xchg_host_->gpu_idx[i] = -1;
            xchg_host_->gpu_wts[i] = 0.0f;
            cpu_idx[i]             = -1;
            continue;
        }
        const std::int32_t sl = lslots[std::size_t(e)];
        if (sl >= 0) {
            auto& sm               = slots_[std::size_t(sl)];
            sm.pin                 = pin;
            sm.lru                 = ++tick_;
            if (sm.hits < 64u) ++sm.hits;
            xchg_host_->gpu_idx[i] = sl;
            xchg_host_->gpu_wts[i]      = xchg_host_->wts[i];
            cpu_idx[i]                  = -1;
            if (first_hit_slot < 0) first_hit_slot = sl;
            ++gpu_hit_count;
            ++stats_.cache_hits;
            ++stats_.gpu_experts;
        } else {
            xchg_host_->gpu_idx[i] = -1;
            xchg_host_->gpu_wts[i] = 0.0f;
            cpu_idx[i]             = e;
            ++cpu_miss_count;
            ++stats_.cache_misses;
            ++stats_.cpu_experts;

            std::uint16_t& f = lfreq[std::size_t(e)];
            if (f < 65535u) ++f;
            // Promote immediately while cache is still filling, or once freq >= promote_hits_.
            const bool eligible = (f >= static_cast<std::uint16_t>(promote_hits_)) ||
                                  (stats_.promotions < static_cast<std::uint64_t>(cache_slots_));
            if (eligible && f > promo_cand_f && !is_expert_promoting(layer_slot, e)) {
                promo_cand_f = f;
                promo_cand   = e;
            }
        }
    }

    // Launch BOTH GPU moe_up_decode AND moe_down_combine_decode (with y_shared) BEFORE CPU runs
    // so 100% of GPU hit compute finishes hidden behind CPU AVX-512 misses!
    if (gpu_hit_count > 0) {
        if (routing.is_default_top8()) {
            for (int i = 0; i < nslots; ++i) {
                if (xchg_host_->gpu_idx[i] < 0) xchg_host_->gpu_idx[i] = first_hit_slot;
            }
        }
        kernels::moe_up_decode(x_dev, M, xchg_dev_->gpu_idx, cache_view_, act_dev, /*pdl=*/false,
                               stream, routing);
        if (join_aux) join_aux();
        kernels::moe_down_combine_decode(act_dev, M, xchg_dev_->gpu_idx, xchg_dev_->gpu_wts,
                                         cache_view_, y_shared_dev, inj_dev, X_dev, /*pdl=*/false,
                                         stream, routing);
    }

    // Run CPU misses on 7950X3D concurrently while RTX 4070 Ti Super finishes GPU hits + shared!
    if (cpu_miss_count > 0) {
        cpu_exec_->eval_decode(xchg_host_->x_bf16, M, cpu_idx, xchg_host_->wts, host_exp,
                               xchg_host_->y_cpu, max_k);
    }

    if (gpu_hit_count > 0 && cpu_miss_count > 0) {
        // GPU already wrote inj * (gpu_routed + y_shared) into X_dev; only add inj * y_cpu (~3 us).
        moe_combine_cpu_gr_kernel<<<dim3(kH / 256, static_cast<unsigned>(M)), 256, 0, stream>>>(
            xchg_dev_->y_cpu, nullptr, inj_dev, X_dev, M);
        CUDA_CHECK(cudaGetLastError());
    } else if (gpu_hit_count == 0) {
        if (join_aux) join_aux();
        moe_combine_cpu_gr_kernel<<<dim3(kH / 256, static_cast<unsigned>(M)), 256, 0, stream>>>(
            xchg_dev_->y_cpu, y_shared_dev, inj_dev, X_dev, M);
        CUDA_CHECK(cudaGetLastError());
    }

    // Keep the 4-deep async promotion ring saturated on transfer_stream_:
    // 1) Drain post-prefill hot-expert re-hydration queue at full PCIe speed (~78 ms for 601 slots).
    // 2) Otherwise promote the hottest cold miss observed on this layer.
    if (rehydrate_cursor_ < rehydrate_queue_.size()) {
        pump_rehydrate_queue(pin, stream);
    } else if (promo_cand >= 0 && find_free_promo_ring() >= 0 && cache_slots_ > 0) {
        launch_promotion(layer_slot, promo_cand, host_exp, pin, stream);
    }
}

void ExpertOffloadManager::run_prefill(std::int32_t layer_slot, const __nv_bfloat16* x_dev,
                                       const float* router_logits_dev, std::int32_t router_ld,
                                       std::int32_t T, const kernels::Nvfp4Experts& host_exp,
                                       const kernels::Nvfp4Experts& uva_exp, float* y_shared_dev,
                                       const float* inj_dev, float* X_dev,
                                       const kernels::MoePrefillWorkspace& prefill_ws,
                                       const kernels::MoeDecodeWorkspace& decode_ws,
                                       std::int32_t next_layer_slot,
                                       const std::uint8_t* next_host_base, cudaStream_t stream,
                                       kernels::MoeRoutingParams routing) {
    if (T <= 0) return;
    if (layer_slot >= 0 && layer_slot < kMaxLayerSlots) {
        host_exp_ptrs_[std::size_t(layer_slot)] = host_exp;
    }

    // Short prefills (T <= 96, e.g. interactive chat turns): run through 8-token decode/cache
    // mini-batches so we avoid copying 20 x 432 MiB (~9 GiB) over PCIe for a few dozen tokens
    // AND preserve the warm decode LRU cache across multi-turn conversations!
    constexpr std::int32_t kShortPrefillMaxT = 96;
    if (T <= kShortPrefillMaxT) {
        kernels::require_moe_decode_workspace(decode_ws, routing);
        for (std::int32_t t0 = 0; t0 < T; t0 += kMaxM) {
            const std::int32_t m = std::min<std::int32_t>(kMaxM, T - t0);
            kernels::moe_route_decode(router_logits_dev + std::size_t(t0) * std::size_t(router_ld),
                                      router_ld, m, decode_ws.idx, decode_ws.wts, stream, routing);
            run_decode(layer_slot, x_dev + std::size_t(t0) * kH, m, decode_ws.idx, decode_ws.wts,
                       decode_ws.act, host_exp,
                       y_shared_dev ? (y_shared_dev + std::size_t(t0) * kH) : nullptr,
                       inj_dev + std::size_t(t0) * dims::kStreams,
                       X_dev + std::size_t(t0) * dims::kStreamHidden, stream, {}, false, routing);
        }
        return;
    }

    ++stats_.prefill_layers;

    // Fallback when pool < 1 full layer (432 MiB): execute directly via UVA zero-copy pointers.
    if (pool_.bytes < ExpertLayerLayout::kTotal) {
        if (!uva_exp.w13) {
            throw std::runtime_error(
                "ExpertOffloadManager::run_prefill: pool < 432 MiB and host experts not CUDA-mapped");
        }
        kernels::moe_prefill(x_dev, router_logits_dev, router_ld, T, uva_exp, y_shared_dev,
                             inj_dev, X_dev, prefill_ws, stream, routing);
        return;
    }

    // Wait for any in-flight decode promotion AND prior main-stream cache reads once before
    // repurposing pool_ for full-layer DMA.
    if (!prefill_dirty_) {
        wait_pending_promotion();
        CUDA_CHECK(cudaEventRecord(main_done_, stream));
        CUDA_CHECK(cudaStreamWaitEvent(transfer_stream_, main_done_, 0));
        prefetched_layer_[0] = -1;
        prefetched_layer_[1] = -1;
        prefill_toggle_      = 0;
        prefill_dirty_       = true;
    }

    auto* stage0 = static_cast<std::uint8_t*>(pool_.p);
    auto* stage1 = double_buffered_ ? (stage0 + ExpertLayerLayout::kTotal) : stage0;
    std::uint8_t* stages[2] = {stage0, stage1};
    const auto* host_base   = host_exp.w13;  // kOffW13Codes == 0

    int buf = 0;
    if (double_buffered_) {
        if (prefetched_layer_[0] == layer_slot) {
            buf                  = 0;
            prefetched_layer_[0] = -1;
            CUDA_CHECK(cudaStreamWaitEvent(stream, prefetch_done_[0], 0));
        } else if (prefetched_layer_[1] == layer_slot) {
            buf                  = 1;
            prefetched_layer_[1] = -1;
            CUDA_CHECK(cudaStreamWaitEvent(stream, prefetch_done_[1], 0));
        } else {
            buf = prefill_toggle_;
            CUDA_CHECK(cudaStreamWaitEvent(stream, prefetch_done_[buf], 0));
            prefetched_layer_[buf] = -1;
            CUDA_CHECK(cudaStreamWaitEvent(stream, compute_done_[buf], 0));
            CUDA_CHECK(cudaMemcpyAsync(stages[buf], host_base, ExpertLayerLayout::kTotal,
                                       cudaMemcpyHostToDevice, stream));
            stats_.pcie_bytes += ExpertLayerLayout::kTotal;
        }

        if (next_host_base != nullptr && next_layer_slot >= 0) {
            const int nxt = buf ^ 1;
            CUDA_CHECK(cudaStreamWaitEvent(transfer_stream_, compute_done_[nxt], 0));
            CUDA_CHECK(cudaMemcpyAsync(stages[nxt], next_host_base, ExpertLayerLayout::kTotal,
                                       cudaMemcpyHostToDevice, transfer_stream_));
            CUDA_CHECK(cudaEventRecord(prefetch_done_[nxt], transfer_stream_));
            prefetched_layer_[nxt] = next_layer_slot;
            stats_.pcie_bytes += ExpertLayerLayout::kTotal;
        }
        prefill_toggle_ = buf ^ 1;
    } else {
        buf = 0;
        CUDA_CHECK(cudaMemcpyAsync(stages[0], host_base, ExpertLayerLayout::kTotal,
                                   cudaMemcpyHostToDevice, stream));
        stats_.pcie_bytes += ExpertLayerLayout::kTotal;
    }

    const kernels::Nvfp4Experts staged_exp = ExpertLayerLayout::bind(stages[buf]);
    kernels::moe_prefill(x_dev, router_logits_dev, router_ld, T, staged_exp, y_shared_dev, inj_dev,
                         X_dev, prefill_ws, stream, routing);
    if (layer_slot >= 0 && layer_slot < kMaxLayerSlots && mode_ == MoeOffloadMode::Hybrid &&
        cache_slots_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(xchg_host_->prefill_counts[layer_slot], prefill_ws.counts,
                                   sizeof(std::int32_t) * dims::kExperts, cudaMemcpyDeviceToHost,
                                   stream));
        prefill_counts_valid_[std::size_t(layer_slot)] = true;
    }
    if (double_buffered_) {
        CUDA_CHECK(cudaEventRecord(compute_done_[buf], stream));
    }
}

}  // namespace qwengine::model
