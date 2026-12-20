// Modified for qwengine from cinference:src/serve/generation_service.cpp @ 383e5db. See NOTICE.
// qwengine changes: no media acquisition or context-cache hints; FIFO of 1 active + max_pending.
#include "serve/generation_service.h"

#include "serve/translate.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwengine::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_invalid_input(const std::exception& exception, const char* code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_request_error(const qwengine::RequestError& exception) {
    throw ApiException(request_error_to_api_error(exception));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) {
        throw_request_error(qwengine::RequestError(RequestErrorKind::Cancelled,
                                                 "client disconnected during preparation"));
    }
    if (Clock::now() >= deadline) {
        throw_request_error(qwengine::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

class ServiceOutputSink final : public qwengine::OutputSink {
public:
    explicit ServiceOutputSink(const StreamSink& sink) : sink_(&sink) {}

    void start(qwengine::GenerationStart start) override {
        if (sink_->on_start) { sink_->on_start(start); }
    }

    void progress(qwengine::PromptProgress progress) override {
        if (sink_->on_progress) { sink_->on_progress(progress); }
    }

    void timing(qwengine::GenerationTimingObservation timing) override {
        if (sink_->on_timing) { sink_->on_timing(timing); }
    }

    void publish(qwengine::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        if (delta.channel == qwengine::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
        } else {
            if (sink_->on_content) { sink_->on_content(delta.text); }
        }
    }

private:
    const StreamSink* sink_ = nullptr;
};

} // namespace

GenerationService::GenerationService(ServeOptions options) : options_(std::move(options)) {
    engine_ = std::make_unique<qwengine::Engine>(options_.engine);
    if (!options_.engine.overlay_path.empty()) {
        overlay_sha256_ = compute_overlay_sha256_hex(options_.engine.overlay_path);
    }
    request_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(std::max<std::int32_t>(1, options_.engine.max_batch)) +
        static_cast<std::size_t>(options_.engine.max_pending_requests));
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_request_lifetime(DeadlinePolicy deadline_policy) const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(qwengine::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
    }
    try {
        const Clock::time_point deadline =
            deadline_policy == DeadlinePolicy::UnboundedStartup
                ? Clock::time_point::max()
                : started + std::chrono::milliseconds(options_.engine.pending_timeout_ms);
        return std::make_shared<RequestLifetime>(request_capacity_, started, deadline);
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           GenerationConsumerMode consumer_mode,
                                           qwengine::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled) const {
    return prepare_impl(request, consumer_mode, observation, std::move(is_cancelled),
                        DeadlinePolicy::ClientPendingTimeout);
}

PreparedRequest GenerationService::prepare_impl(const GenerationRequest& request,
                                                GenerationConsumerMode consumer_mode,
                                                qwengine::GenerationObservationOptions observation,
                                                std::function<bool()> is_cancelled,
                                                DeadlinePolicy deadline_policy) const {
    PreparedRequest prepared;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    qwengine::RequestOptions request_options  = to_request_options(request, options_, semantics);
    prepared.thinking_budget   = request_options.execution.thinking.budget;
    prepared.reasoning_effort  = semantics.reasoning_effort;
    prepared.preserve_thinking = semantics.preserve_thinking;
    prepared.lifetime          = acquire_request_lifetime(deadline_policy);

    try {
        qwengine::PromptInput input = to_prompt_input(request, semantics);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        qwengine::PreparedPrompt prompt = engine_->prepare(std::move(input), control);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.enable_thinking = prompt.summary().starts_in_reasoning;
        if (!prepared.enable_thinking) {
            request_options.execution.thinking.budget.reset();
            prepared.thinking_budget.reset();
        }
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.preparation   = prompt.preparation_stats();
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              consumer_mode == GenerationConsumerMode::Streaming
                                                  ? qwengine::OutputConsumerMode::Streaming
                                                  : qwengine::OutputConsumerMode::Aggregate,
                                              observation, prepared.lifetime->deadline);
        prepared.sampling = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.engine.pending_timeout_ms);
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    try {
        qwengine::PromptInput input = to_prompt_input(request, semantics);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(engine_->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) { output_sink = std::make_unique<ServiceOutputSink>(*sink); }
    qwengine::CancellationView cancellation;
    if (is_cancelled || (sink != nullptr && sink->is_cancelled)) {
        cancellation = qwengine::CancellationView([external = std::move(is_cancelled), sink]() {
            return (external && external()) ||
                   (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });
    }
    qwengine::GenerationResult result;
    try {
        result = prepared.generation.wait(output_sink.get(), cancellation);
    } catch (const qwengine::RequestError& exception) { throw_request_error(exception); }
    return make_generation_outcome(std::move(result), prepared.prepare_seconds);
}

qwengine::StateSnapshotInfo GenerationService::create_state_snapshot(
    const GenerationRequest* request, const std::vector<qwengine::TokenId>* prefix_tokens,
    std::string snapshot_id, std::optional<std::string> parent_snapshot) {
    try {
        std::optional<qwengine::PreparedPrompt> prepared;
        if (prefix_tokens != nullptr) {
            prepared = engine_->prepare_tokens(*prefix_tokens, /*allow_prefix_reuse=*/true);
        } else if (request != nullptr) {
            const ResolvedPromptSemantics semantics = resolve_prompt_semantics(*request, options_);
            qwengine::PromptInput input             = to_prompt_input(*request, semantics);
            if (!input.messages.empty() &&
                (input.messages.back().role == qwengine::ChatRole::System ||
                 input.messages.back().role == qwengine::ChatRole::Developer ||
                 input.messages.back().role == qwengine::ChatRole::Assistant)) {
                input.options.add_generation_prompt = false;
            }
            prepared                                = engine_->prepare(std::move(input));
        }
        return engine_->create_state_snapshot(std::move(prepared), std::move(snapshot_id),
                                              std::move(parent_snapshot));
    } catch (const ApiException&) {
        throw;
    } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_request");
    }
}

std::vector<qwengine::StateSnapshotInfo> GenerationService::list_state_snapshots() const {
    try {
        return engine_->list_state_snapshots();
    } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    }
}

bool GenerationService::delete_state_snapshot(std::string_view snapshot_id) {
    try {
        return engine_->delete_state_snapshot(snapshot_id);
    } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    }
}

void GenerationService::clear_state_snapshots() {
    try {
        engine_->clear_state_snapshots();
    } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    }
}

qwengine::TokenLogprobsResult GenerationService::compute_token_logprobs(
    std::vector<qwengine::TokenId> token_ids, std::int32_t start_idx,
    std::optional<qwengine::MoeRoutingConfig> moe_routing,
    float temperature, std::int32_t top_k) {
    try {
        return engine_->compute_token_logprobs(std::move(token_ids), start_idx,
                                               std::move(moe_routing), temperature, top_k);
    } catch (const ApiException&) {
        throw;
    } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_request");
    }
}

qwengine::TokenLogprobsResult GenerationService::compute_chat_token_logprobs(
    const GenerationRequest& request, std::int32_t start_idx,
    float temperature, std::int32_t top_k) {
    try {
        const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
        qwengine::PromptInput input             = to_prompt_input(request, semantics);
        qwengine::PreparedPrompt prompt         = engine_->prepare(std::move(input));
        return engine_->compute_token_logprobs(prompt.token_ids(), start_idx, request.moe_routing,
                                               temperature, top_k);
    } catch (const ApiException&) {
        throw;
    } catch (const qwengine::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

void GenerationService::warmup() {
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    turn.content.push_back(ContentPart{.text = "hi", .type_raw = "text"});
    request.messages.push_back(std::move(turn));
    request.max_tokens = 4;
    PreparedRequest prepared = prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {},
                                            DeadlinePolicy::UnboundedStartup);
    run(prepared, nullptr);
}

} // namespace qwengine::serve
