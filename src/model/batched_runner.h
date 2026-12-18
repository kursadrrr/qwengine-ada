#pragma once

// Opt-in single-weight continuous batched decode runner for high-VRAM GPUs (e.g. Blackwell 96 GB).
// When EngineOptions::max_batch == 1 (default, including 16 GB sm_89 1M serving), this class is
// never instantiated and adds 0 B VRAM and zero runtime overhead.
//
// Architecture (verified bit-exact 0.00e+00 vs independent B=1):
//   * Single shared ModelWeights copy in VRAM (~22.5 GiB).
//   * B_max independent ModelState slots (QSA K8V8 KV + GDN FP32 state + PLE conv + indexer rings).
//   * Per-slot SamplingConfig + token_counts (counter RNG keyed by request seed & logical position).
//   * VRAM PrefixForkCache (LRU of recent text prefill states + first logits) for ~0.4 ms D2D fork
//     on G=4 identical-prompt RLVR rollouts.
//   * Steady-state active == B_max replays one pre-captured CUDA Graph (~996 tok/s @ B=8);
//     partial batches (1 <= active < B_max) execute eager over compacted active slots only
//     (zero writes to inactive slot states or RNG).
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/state.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <vector>

namespace qwengine::model {

struct BatchedSlotInput {
    std::int32_t slot  = 0;
    std::int32_t token = 0;
    std::int32_t pos   = 0;
    std::int32_t prev1 = dims::kEosToken;
    std::int32_t prev2 = dims::kEosToken;
};

class BatchedRunner {
public:
    BatchedRunner(ModelRuntime& rt, std::int32_t max_batch, bool use_graphs);
    ~BatchedRunner() = default;

    BatchedRunner(const BatchedRunner&)            = delete;
    BatchedRunner& operator=(const BatchedRunner&) = delete;

    [[nodiscard]] std::int32_t max_batch() const noexcept { return max_batch_; }
    [[nodiscard]] std::size_t state_pool_bytes() const noexcept;

    // Prefill (or D2D-fork from PrefixForkCache) `prompt` into `slot`, initialize per-slot
    // sampling config & token_counts, and sample the first generated token at position n-1.
    void prefill_into_slot(std::int32_t slot,
                           std::span<const std::int32_t> prompt,
                           bool allow_prefix_reuse,
                           const kernels::SamplingConfig& sampling,
                           std::int32_t& out_reused,
                           std::int32_t& out_first_token,
                           double& out_prefill_ms);

    // Run one batched decode step across all `active` slots (1 <= active.size() <= max_batch)
    // and sample one next token per slot using each slot's independent SamplingConfig & position.
    void step_active(const std::vector<BatchedSlotInput>& active,
                     std::vector<std::int32_t>& out_tokens);

    // Advance a single slot by one forced control token (e.g. thinking-budget </think> injection)
    // without touching any other slot.
    void advance_slot_forced(const BatchedSlotInput& in);

    // Drop cached CUDA graph and prefix cache (e.g. if runtime moe_routing changes).
    void reset_graphs_and_cache();

private:
    struct PrefixCacheEntry {
        std::vector<std::int32_t> tokens;
        DeviceBuffer non_pos;
        DeviceBuffer pos_kv;
        DeviceBuffer first_logits;
        std::uint64_t lru_tick = 0;
    };

    void run_forward_batched(const std::vector<ModelState*>& states,
                             const std::int32_t* d_tokens,
                             const std::int32_t* d_positions,
                             const std::int32_t* d_ple_hist,
                             std::int32_t B,
                             cudaStream_t s);
    void ensure_full_graph_captured();
    void fork_rt_state_to_slot(std::int32_t slot, std::int32_t pos, cudaStream_t s);
    void save_prefix_cache(std::span<const std::int32_t> prompt, const float* d_logits,
                           cudaStream_t s);
    PrefixCacheEntry* find_prefix_cache(std::span<const std::int32_t> prompt);

    ModelRuntime& rt_;
    std::int32_t max_batch_ = 1;
    bool use_graphs_        = true;

    std::vector<std::unique_ptr<ModelState>> slots_;
    std::vector<DeviceBuffer> token_counts_;
    DeviceBuffer d_sample_cfgs_;  // [max_batch_] kernels::SamplingConfig
    DeviceBuffer d_tokens_;       // [max_batch_] int32
    DeviceBuffer d_positions_;    // [max_batch_] int32
    DeviceBuffer d_ple_hist_;     // [2 * max_batch_] int32
    DeviceBuffer d_sampled_;      // [max_batch_] int32
    DeviceBuffer d_prefill_pos_;  // [1] int32
    DeviceBuffer stage_np_;
    DeviceBuffer stage_kv_;

    std::vector<std::int32_t> h_tokens_;
    std::vector<std::int32_t> h_positions_;
    std::vector<std::int32_t> h_ple_hist_;
    std::vector<std::int32_t> h_sampled_;

    bool graph_captured_ = false;
    DecodeGraphExecutable full_graph_;

    static constexpr std::size_t kMaxPrefixCacheEntries = 12;
    static constexpr std::int32_t kMaxPrefixCacheTokens = 16384;
    std::vector<PrefixCacheEntry> prefix_cache_;
    std::uint64_t cache_tick_ = 0;
};

} // namespace qwengine::model
