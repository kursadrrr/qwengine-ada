// Modified for qwengine from cinference:include/ninfer/engine.h @ 383e5db. See NOTICE.
// qwengine changes: namespace, single request, no media/context-cache summaries.

#pragma once

#include "qwengine/types.h"

#include <chrono>
#include <memory>
#include <string_view>
#include <vector>

namespace qwengine {

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& preparation_stats() const noexcept;
    [[nodiscard]] const std::vector<TokenId>& token_ids() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;

    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;

    // Raw token input for repeatable correctness and performance measurement.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_reuse = true) const;

    // Pack-tokenizer raw-text encoding. No chat template or implicit special token is added.
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    // Enqueues synchronously into the FIFO (one active request). Destroying an unconsumed handle
    // cancels its request. Streaming mode requires a non-null sink in wait() and publishes one
    // GenerationStart before output deltas; Aggregate mode requires a null sink.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputConsumerMode consumer_mode                       = OutputConsumerMode::Aggregate,
           GenerationObservationOptions observation               = {},
           std::chrono::steady_clock::time_point pending_deadline = {});

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    // Named state forking API (~0.1 ms VRAM D2D GDN+PLE+KV restore for TTC / GRPO prefix branching).
    // When `prompt` is nullopt, snapshots the current active sequence state.
    StateSnapshotInfo create_state_snapshot(std::optional<PreparedPrompt> prompt,
                                            std::string snapshot_id                     = {},
                                            std::optional<std::string> parent_snapshot  = {});
    [[nodiscard]] std::vector<StateSnapshotInfo> list_state_snapshots() const;
    bool delete_state_snapshot(std::string_view snapshot_id);
    void clear_state_snapshots();

    // Exact FP32 per-token prefill logprobs: returns log P(token_ids[i] | token_ids[0..i-1])
    // for all i in [start_idx, token_ids.size()). Optional temperature & top_k match sampler μ.
    TokenLogprobsResult compute_token_logprobs(std::vector<TokenId> token_ids,
                                               std::int32_t start_idx                     = 1,
                                               std::optional<MoeRoutingConfig> moe_routing = {},
                                               float temperature                          = 1.0f,
                                               std::int32_t top_k                         = 0);

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] std::uint32_t config_max_position_embeddings() const;
    [[nodiscard]] LoadSummary load_summary() const;
    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] bool is_available() const;

    void reset_memory_peaks() noexcept;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace qwengine
