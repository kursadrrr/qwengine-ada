// Modified for qwengine from cinference:src/serve/generation_service.h @ 383e5db. See NOTICE.
// qwengine changes: single-engine FIFO (1 active + max_pending queued), no media/context cache.
#pragma once

// Product-side adapter from one protocol-neutral generation request to the public Engine. Wire
// adapters normalize before this layer and render IDs, usage, and response events after it.

#include "qwengine/engine.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qwengine::serve {

struct RequestLifetime;
struct RequestCapacity;

struct GenerationMetrics {
    double prepare_seconds         = 0.0;
    double ttft_seconds            = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    // Prompt tokens restored from a session snapshot (OpenAI usage cached_tokens).
    std::uint32_t reused_prompt_tokens = 0;
    double state_restore_ms            = 0.0;
};

struct GenerationOutcome {
    std::string text;
    std::string reasoning;
    std::vector<qwengine::TokenId> generated_token_ids;
    std::vector<qwengine::GeneratedToolCall> tool_calls;
    qwengine::ToolCallParseDiagnostics tool_call_parse;
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int reasoning_tokens  = 0;
    qwengine::ThinkingBudgetStats thinking;
    qwengine::FinishReason finish_reason = qwengine::FinishReason::OutputLimit;
    std::optional<std::string> matched_stop_string;
    std::optional<std::string> snapshot_id;
    GenerationMetrics metrics;
};

// Builds the protocol outcome from an Engine result (engine-independent).
GenerationOutcome make_generation_outcome(qwengine::GenerationResult result, double prepare_seconds);

// Computes lowercase hex SHA-256 of a file (returns empty string if path is empty or unreadable).
[[nodiscard]] std::string compute_file_sha256_hex(const std::filesystem::path& path);

// Resolves directory overlays (<dir>/overlay.safetensors, matching SafetensorsModel::apply_overlay)
// and computes lowercase hex SHA-256 of the effective overlay file.
[[nodiscard]] std::string compute_overlay_sha256_hex(const std::filesystem::path& overlay_path);

struct StreamSink {
    std::function<void(const qwengine::GenerationStart& start)> on_start;
    std::function<void(const qwengine::PromptProgress& progress)> on_progress;
    std::function<void(const qwengine::GenerationTimingObservation& timing)> on_timing;
    std::function<void(const std::string& delta_text)> on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    std::function<bool()> is_cancelled;
};

enum class GenerationConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

// Translate Engine request failures into the shared protocol-neutral HTTP error contract.
ApiError request_error_to_api_error(const qwengine::RequestError& exception);

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its admission reservation until the HTTP response is released and is consumed
// exactly once by run().
struct PreparedRequest {
    qwengine::GenerationHandle generation;
    qwengine::ResolvedSamplingParameters sampling;
    double prepare_seconds = 0.0;
    PromptPreparationStats preparation;
    int prompt_tokens    = 0;
    bool enable_thinking = true;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<qwengine::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::shared_ptr<RequestLifetime> lifetime;
};

class GenerationService {
public:
    explicit GenerationService(ServeOptions options);

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const qwengine::EngineOptions& engine_options() const { return engine_->options(); }
    [[nodiscard]] std::uint32_t config_max_position_embeddings() const {
        return engine_->config_max_position_embeddings();
    }
    [[nodiscard]] const std::string& overlay_sha256() const noexcept { return overlay_sha256_; }
    [[nodiscard]] qwengine::LoadSummary load_summary() const { return engine_->load_summary(); }
    [[nodiscard]] qwengine::MemorySummary memory_summary() const { return engine_->memory_summary(); }
    [[nodiscard]] qwengine::RuntimeStats runtime_stats() const { return engine_->runtime_stats(); }
    [[nodiscard]] bool is_available() const { return engine_->is_available(); }
    [[nodiscard]] qwengine::ModelSamplingDefaults sampling_defaults() const {
        return engine_->sampling_defaults();
    }

    // Admission: at most 1 active + engine max_pending_requests queued; beyond that 429.
    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
                                          GenerationConsumerMode consumer_mode,
                                          qwengine::GenerationObservationOptions observation = {},
                                          std::function<bool()> is_cancelled = {}) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const;

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {});

    // Named state forking API (supports chat request, raw prefix_tokens, or current state).
    qwengine::StateSnapshotInfo create_state_snapshot(
        const GenerationRequest* request,
        const std::vector<qwengine::TokenId>* prefix_tokens,
        std::string snapshot_id                    = {},
        std::optional<std::string> parent_snapshot = {});
    [[nodiscard]] std::vector<qwengine::StateSnapshotInfo> list_state_snapshots() const;
    bool delete_state_snapshot(std::string_view snapshot_id);
    void clear_state_snapshots();

    // Per-token prefill logprobs (accepts raw token_ids OR renders a chat GenerationRequest).
    qwengine::TokenLogprobsResult compute_token_logprobs(
        std::vector<qwengine::TokenId> token_ids, std::int32_t start_idx = 1,
        std::optional<qwengine::MoeRoutingConfig> moe_routing = {},
        float temperature = 1.0f, std::int32_t top_k = 0);
    qwengine::TokenLogprobsResult compute_chat_token_logprobs(
        const GenerationRequest& request, std::int32_t start_idx = 1,
        float temperature = 1.0f, std::int32_t top_k = 0);

    void warmup();

private:
    enum class DeadlinePolicy : std::uint8_t {
        ClientPendingTimeout,
        UnboundedStartup,
    };

    [[nodiscard]] PreparedRequest prepare_impl(const GenerationRequest& req,
                                               GenerationConsumerMode consumer_mode,
                                               qwengine::GenerationObservationOptions observation,
                                               std::function<bool()> is_cancelled,
                                               DeadlinePolicy deadline_policy) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_request_lifetime(DeadlinePolicy deadline_policy) const;

    ServeOptions options_;
    std::string overlay_sha256_;
    std::unique_ptr<qwengine::Engine> engine_;
    std::shared_ptr<RequestCapacity> request_capacity_;
};

} // namespace qwengine::serve
