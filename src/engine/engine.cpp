// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Cancellation (handle destruction, CancellationView, sink failure) is honoured
// between prefill chunks and decode steps. Prompt rendering/tokenization runs on the caller thread
// (the frontend is immutable).
#include "qwengine/engine.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/batched_runner.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "model/step_kernels.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats = kMaxLookupDrafts;

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Thrown from the prefill hook to abort a cancelled prompt at a chunk boundary.
struct PrefillCancelled {
    std::int32_t position = 0;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

void clamp_media_lcp(std::span<const text::PreparedText::MediaTokenSpan> a,
                     std::span<const text::PreparedText::MediaTokenSpan> b, std::size_t& lcp) {
    for (const auto& sa : a) {
        if (static_cast<std::size_t>(sa.start_token) >= lcp) break;
        if (static_cast<std::size_t>(sa.end_token) > lcp) {
            lcp = static_cast<std::size_t>(sa.start_token);
            break;
        }
        const bool matched = std::any_of(b.begin(), b.end(), [&](const auto& sb) {
            return sb.start_token == sa.start_token && sb.end_token == sa.end_token &&
                   sb.content_hash == sa.content_hash;
        });
        if (!matched) {
            lcp = static_cast<std::size_t>(sa.start_token);
            break;
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};
    std::atomic<bool> dequeued{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

const std::vector<TokenId>& PreparedPrompt::token_ids() const noexcept {
    static const std::vector<TokenId> empty{};
    return impl_ ? impl_->text.token_ids : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);
    bool expire_if_queued(const std::shared_ptr<RequestState>& request);
    void run_control(std::function<void()> fn);

    struct ControlEntry {
        std::function<void()> fn;
        std::shared_ptr<std::promise<void>> done;
    };

    EngineOptions options;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    std::deque<ControlEntry> control_queue;
    bool stopping  = false;
    bool active    = false;
    bool available = false;
    std::shared_ptr<RequestState> current;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::uint32_t config_max_position_embeddings = 0;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    void run(std::promise<void>* ready);
    void run_batched_loop();
    void start_runtime();
    void process(RequestState& request);
    void publish_stats();

public:
    StateSnapshotInfo create_state_snapshot_on_worker(std::optional<text::PreparedText> prompt,
                                                      std::string snapshot_id,
                                                      std::optional<std::string> parent_snapshot);
    std::vector<StateSnapshotInfo> list_state_snapshots_on_worker() const;
    bool delete_state_snapshot_on_worker(std::string_view snapshot_id);
    void clear_state_snapshots_on_worker();
    TokenLogprobsResult compute_token_logprobs_on_worker(std::vector<TokenId> token_ids,
                                                         std::int32_t start_idx,
                                                         std::optional<MoeRoutingConfig> moe_routing,
                                                         float temperature = 1.0f,
                                                         std::int32_t top_k = 0);

private:
    std::thread worker_;

    // Engine-thread state.
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<model::BatchedRunner> batched_runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::SessionStore> sessions_;
    std::unique_ptr<engine::NamedSnapshotStore> named_snapshots_;
    text::PromptLookup lookup_;
    std::vector<std::int32_t> seq_;
    std::vector<text::PreparedText::MediaTokenSpan> seq_media_;
    RuntimeStats local_;
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      frontend([&] {
          if (options.model_dir.empty()) {
              throw std::invalid_argument("EngineOptions.model_dir is empty");
          }
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.max_context >
              std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                            (kernels::kQsaKvPageTokens - 1))) {
              throw std::invalid_argument("max_context exceeds the page-aligned position range");
          }
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{options.chat_template_path, options.max_context});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        if (current) current->cancelled.store(true);
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

bool Engine::Impl::expire_if_queued(const std::shared_ptr<RequestState>& request) {
    std::lock_guard lock(mu);
    for (auto it = queue.begin(); it != queue.end(); ++it) {
        if (*it == request) {
            queue.erase(it);
            return true;
        }
    }
    return false;
}

void Engine::Impl::run_control(std::function<void()> fn) {
    auto done = std::make_shared<std::promise<void>>();
    auto fut  = done->get_future();
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        control_queue.push_back(ControlEntry{std::move(fn), std::move(done)});
    }
    cv.notify_all();
    fut.get();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (cudaSetDevice(options.device) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    std::filesystem::path dflash_dir = options.dflash_dir;
    if (dflash_dir.empty() && options.speculative.backend == SpeculativeBackend::DFlash) {
        if (std::filesystem::exists(options.model_dir / "dflash2" / "config.json")) {
            dflash_dir = options.model_dir / "dflash2";
        } else {
            throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool batched_mode = options.max_batch > 1;
    if (batched_mode) {
        options.speculative.backend = SpeculativeBackend::None;
    }
    const bool mtp = !batched_mode && !dflash &&
                     (options.speculative.backend == SpeculativeBackend::Auto ||
                      options.speculative.backend == SpeculativeBackend::Mtp);
    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.overlay_path          = options.overlay_path;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.loop_dir              = options.loop_dir;
    ro.loop_depth            = options.loop_depth;
    ro.loop_cd_omega         = options.loop_cd_omega;
    ro.loop_cd_ref_first     = options.loop_cd_ref_first;
    ro.max_context           = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    switch (options.kv_cache) {
    case KvCacheStorage::K8V8:
        ro.kv = kernels::QsaKvFormat::K8V8;
        break;
    case KvCacheStorage::K8V4:
        ro.kv = kernels::QsaKvFormat::K8V4;
        break;
    case KvCacheStorage::BF16:
        ro.kv = kernels::QsaKvFormat::BF16;
        break;
    }
    ro.dense_bf16      = options.dense_bf16;
    ro.dense_bf16_from = options.dense_bf16_from;
    ro.kv_host         = options.kv_host;
    ro.kv_vram_tokens  = static_cast<int32_t>(options.kv_vram_tokens);
    ro.mtp             = mtp;
    ro.read_threads    = options.read_threads;
    ro.gpu_moe_layers  = options.gpu_moe_layers;
    ro.expert_cache_mb = options.expert_cache_mb;
    ro.moe_offload     = options.moe_offload;
    ro.cpu_threads     = options.cpu_threads;
    ro.moe_routing     = options.moe_routing;

    rt_                 = std::make_unique<model::ModelRuntime>(ro);
    options.moe_routing = rt_->moe_routing();
    runner_             = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph, mtp,
                                                              /*logit_diagnostics=*/false, dflash);
    if (batched_mode) {
        batched_runner_ = std::make_unique<model::BatchedRunner>(
            *rt_, options.max_batch, options.use_cuda_graph);
    } else {
        runner_->warmup_graphs();
    }
    const int source_cap = dflash ? engine::SpeculationController::kMaxDflashDrafts
                                  : engine::SpeculationController::kMaxMtpDrafts;
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts,
                                  static_cast<std::uint32_t>(source_cap)));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    controller_ = std::make_unique<engine::SpeculationController>(
        to_mode(options.speculative.backend), max_mtp, max_look,
        rt_->weights().has_offloaded_experts());
    sessions_        = std::make_unique<engine::SessionStore>(options.snapshots);
    named_snapshots_ = std::make_unique<engine::NamedSnapshotStore>();

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture              = "qwen4_moe";
    load.model_name                = "Qwen4-35B-A3B";
    load.model_dir                 = options.model_dir;
    load.load_seconds              = seconds_between(t0, Clock::now());
    load.bytes_read                = ws.bytes_read;
    load.host_to_device_bytes      = ws.h2d_bytes;
    config_max_position_embeddings = static_cast<std::uint32_t>(
        std::max<std::int32_t>(0, rt_->config().max_positions));

    memory.device               = options.device;
    memory.max_context          = options.max_context;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() +
        rt_->loop_weights().vram_bytes() + rt_->ple_vram_bytes();
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes() + rt_->expert_cache_vram_bytes();
    memory.state_bytes          = rt_->state().bytes() +
                                  (batched_runner_ ? batched_runner_->state_pool_bytes() : 0U);
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = options.snapshots;
    available                   = true;
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();

    if (batched_runner_) {
        run_batched_loop();
    } else for (;;) {
        std::shared_ptr<RequestState> request;
        ControlEntry control_entry;
        {
            std::unique_lock lock(mu);
            cv.wait(lock, [this] { return stopping || !control_queue.empty() || !queue.empty(); });
            if (stopping) break;
            if (!control_queue.empty()) {
                control_entry = std::move(control_queue.front());
                control_queue.pop_front();
                active = true;
            } else {
                request = std::move(queue.front());
                queue.pop_front();
                request->dequeued.store(true, std::memory_order_release);
                active  = true;
                current = request;
            }
        }
        if (control_entry.done) {
            std::exception_ptr err;
            try {
                if (control_entry.fn) control_entry.fn();
            } catch (...) {
                err = std::current_exception();
            }
            control_entry.fn = nullptr;
            publish_stats();
            {
                std::lock_guard lock(mu);
                active = false;
            }
            if (err) {
                control_entry.done->set_exception(std::move(err));
            } else {
                control_entry.done->set_value();
            }
            continue;
        }
        try {
            process(*request);
        } catch (...) {
            request->fail(std::current_exception());
        }
        publish_stats();
        std::lock_guard lock(mu);
        active = false;
        current.reset();
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    std::deque<ControlEntry> abandoned_ctrl;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
        abandoned_ctrl.swap(control_queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    for (auto& entry : abandoned_ctrl) {
        if (entry.done) {
            entry.done->set_exception(std::make_exception_ptr(
                RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
        }
    }
    abandoned_ctrl.clear();
    named_snapshots_.reset();
    batched_runner_.reset();
    runner_.reset();
    rt_.reset();
}


void Engine::Impl::run_batched_loop() {
    const std::int32_t B_max    = batched_runner_->max_batch();
    const std::int32_t capacity = rt_->options().max_context;

    struct BatchSlot {
        bool active = false;
        std::shared_ptr<RequestState> rq;
        std::optional<text::OutputSession> output_session;
        GenerationResult result;
        std::vector<TokenId> generated;
        Clock::time_point t_begin{};
        Clock::time_point t_first{};
        Clock::time_point t_decode{};
        std::uint32_t effective   = 0;
        FinishReason limit_reason = FinishReason::OutputLimit;
        std::int32_t pos          = 0;
        std::int32_t next_token   = 0;
        std::int32_t prev1        = dims::kEosToken;
        std::int32_t prev2        = dims::kEosToken;
        text::OutputDecision decision;
        bool skip_anchor_on_control = false;

        void reset_slot() {
            active = false;
            rq.reset();
            output_session.reset();
            result = GenerationResult{};
            generated.clear();
            effective = 0;
            pos = next_token = 0;
            prev1 = prev2 = dims::kEosToken;
            decision = text::OutputDecision{};
            skip_anchor_on_control = false;
        }
    };

    std::vector<BatchSlot> slots(static_cast<std::size_t>(B_max));
    std::int32_t active_count = 0;

    auto publish_slot = [](BatchSlot& sl, text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? sl.result.reasoning : sl.result.content) +=
                delta.text;
            if (sl.rq->streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                sl.rq->push(std::move(e));
            }
        }
    };

    auto push_slot_timing = [](BatchSlot& sl) {
        if (!sl.rq->streaming() || !sl.rq->observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{
            static_cast<std::uint32_t>(sl.generated.size()),
            ns_between(sl.t_begin, sl.t_first),
            ns_between(sl.t_first, Clock::now())};
        sl.rq->push(std::move(e));
    };

    auto feed_slot = [&](BatchSlot& sl, TokenId tok) {
        const auto remaining = static_cast<std::uint32_t>(sl.effective - sl.generated.size());
        text::OutputDecision dec = sl.output_session->preview_model(
            std::span<const TokenId>(&tok, 1), remaining, sl.limit_reason);
        publish_slot(sl, sl.output_session->commit_preview());
        if (dec.accepted_tokens > 0) {
            sl.generated.push_back(tok);
        }
        push_slot_timing(sl);
        return dec;
    };

    auto finalize_slot = [&](BatchSlot& sl) {
        const auto t_end                          = Clock::now();
        sl.result.timings.decode_seconds          = seconds_between(sl.t_decode, t_end);
        sl.result.timings.generation_wall_seconds = seconds_between(sl.t_first, t_end);
        sl.result.generated_token_ids             = std::move(sl.generated);
        sl.result.finish_reason                   = sl.decision.finish_reason;
        sl.result.matched_stop_string             = sl.output_session->matched_stop_string();
        sl.result.tool_calls                      = sl.output_session->take_tool_calls();
        sl.result.tool_call_parse                 = sl.output_session->tool_call_parse_diagnostics();
        sl.result.reasoning_tokens                = sl.output_session->reasoning_tokens();
        sl.result.thinking                        = sl.output_session->thinking_stats();
        sl.result.timings.total_seconds =
            sl.rq->preparation.seconds + seconds_between(sl.rq->submitted, t_end);
        auto req_ptr = sl.rq;
        auto res     = std::move(sl.result);
        sl.reset_slot();
        --active_count;
        req_ptr->finish(std::move(res));
    };

    auto apply_control_if_needed = [&](std::int32_t b, BatchSlot& sl) {
        while (!sl.decision.finished() &&
               sl.decision.continuation == text::ContinuationAction::ApplyTargetControl) {
            const auto control_span = sl.output_session->pending_control_tokens();
            const std::vector<TokenId> control(control_span.begin(), control_span.end());
            std::vector<TokenId> forced;
            if (!sl.skip_anchor_on_control) forced.push_back(sl.next_token);
            sl.skip_anchor_on_control = false;
            if (control.size() > 1) {
                forced.insert(forced.end(), control.begin(), control.end() - 1);
            }
            for (const TokenId ftok : forced) {
                if (sl.pos + 1 > capacity) break;
                batched_runner_->advance_slot_forced({b, ftok, sl.pos, sl.prev1, sl.prev2});
                sl.prev2 = sl.prev1;
                sl.prev1 = ftok;
                sl.pos += 1;
                ++local_.decode_steps;
            }
            const auto remaining = static_cast<std::uint32_t>(sl.effective - sl.generated.size());
            sl.decision          = sl.output_session->preview_control(control, remaining);
            publish_slot(sl, sl.output_session->commit_preview());
            sl.generated.insert(sl.generated.end(), control.begin(), control.end());
            push_slot_timing(sl);
            if (!control.empty()) sl.next_token = control.back();
        }
    };

    auto needs_solo_fallback = [&](const RequestState& rq) -> bool {
        if (!rq.prompt.media.empty()) return true;
        if (rq.options.execution.parent_snapshot.has_value()) return true;
        if (rq.options.execution.snapshot_tag.has_value()) return true;
        if (rq.options.execution.fork_from_prefix) return true;
        if (rq.options.execution.moe_routing.has_value() &&
            !rt_->moe_routing().equivalent_to(*rq.options.execution.moe_routing)) {
            return true;
        }
        return false;
    };

    for (;;) {
        ControlEntry control_entry;
        std::shared_ptr<RequestState> solo_req;
        std::vector<std::pair<std::int32_t, std::shared_ptr<RequestState>>> to_admit;

        {
            std::unique_lock lock(mu);
            if (active_count == 0) {
                active = false;
                current.reset();
                cv.wait(lock, [this] {
                    return stopping || !control_queue.empty() || !queue.empty();
                });
            }
            if (stopping && active_count == 0) break;

            if (!control_queue.empty()) {
                if (active_count == 0) {
                    control_entry = std::move(control_queue.front());
                    control_queue.pop_front();
                    active = true;
                }
            } else if (!stopping) {
                for (std::int32_t b = 0; b < B_max && !queue.empty(); ++b) {
                    if (slots[std::size_t(b)].active) continue;
                    const auto& front_rq = queue.front();
                    if (needs_solo_fallback(*front_rq)) {
                        if (active_count == 0 && to_admit.empty()) {
                            solo_req = std::move(queue.front());
                            queue.pop_front();
                            solo_req->dequeued.store(true, std::memory_order_release);
                            active  = true;
                            current = solo_req;
                        }
                        break;
                    }
                    auto rq = std::move(queue.front());
                    queue.pop_front();
                    rq->dequeued.store(true, std::memory_order_release);
                    active = true;
                    to_admit.emplace_back(b, std::move(rq));
                }
            }
        }

        if (control_entry.done) {
            std::exception_ptr err;
            try {
                if (control_entry.fn) control_entry.fn();
            } catch (...) {
                err = std::current_exception();
            }
            control_entry.fn = nullptr;
            publish_stats();
            {
                std::lock_guard lock(mu);
                active = false;
            }
            if (err) {
                control_entry.done->set_exception(std::move(err));
            } else {
                control_entry.done->set_value();
            }
            continue;
        }

        if (solo_req) {
            try {
                process(*solo_req);
            } catch (...) {
                solo_req->fail(std::current_exception());
            }
            batched_runner_->reset_graphs_and_cache();
            publish_stats();
            std::lock_guard lock(mu);
            active = false;
            current.reset();
            continue;
        }

        // Admit new requests into free batch slots (prefill or ~0.4 ms D2D fork!)
        for (auto& [b, rq] : to_admit) {
            BatchSlot& sl = slots[std::size_t(b)];
            sl.reset_slot();
            sl.rq                       = rq;
            sl.t_begin                  = Clock::now();
            sl.result.prompt            = rq->summary;
            sl.result.thinking.configured_budget =
                rq->options.execution.thinking.disable_thinking_control
                    ? std::nullopt
                    : rq->options.execution.thinking.budget;
            sl.result.speculative.backend     = SpeculativeBackend::None;
            sl.result.timings.prepare_seconds = rq->preparation.seconds;
            try {
                if (rq->cancelled.load()) {
                    sl.result.finish_reason = FinishReason::Cancelled;
                    rq->finish(std::move(sl.result));
                    sl.reset_slot();
                    continue;
                }
                if (sl.t_begin > rq->deadline) {
                    throw RequestError(RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting in the queue");
                }
                const std::vector<std::int32_t>& prompt = rq->prompt.token_ids;
                const auto n                            = static_cast<std::int32_t>(prompt.size());
                if (n == 0) {
                    throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
                }
                if (n >= capacity) {
                    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                                       "prompt of " + std::to_string(n) +
                                           " tokens leaves no room in context " +
                                           std::to_string(capacity));
                }
                const std::uint32_t requested = rq->options.execution.requested_output_tokens;
                const auto room               = static_cast<std::uint32_t>(capacity - n);
                sl.effective                  = std::min(requested, room);
                sl.limit_reason =
                    requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

                sl.output_session.emplace(frontend.make_output_session(
                    rq->prompt, rq->options.stop, rq->options.output,
                    rq->options.execution.thinking));
                try {
                    sl.output_session->validate_generation_capacity(sl.effective);
                } catch (const std::invalid_argument& error) {
                    throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                       error.what());
                }

                kernels::SamplingConfig sampling;
                sampling.temperature       = rq->sampling.temperature;
                sampling.top_k             = rq->sampling.top_k;
                sampling.top_p             = rq->sampling.top_p;
                sampling.min_p             = rq->sampling.min_p;
                sampling.presence_penalty  = rq->sampling.presence_penalty;
                sampling.frequency_penalty = rq->sampling.frequency_penalty;
                sampling.seed              = rq->sampling.seed;

                const bool allow_reuse =
                    rq->prompt.allow_prefix_reuse && rq->options.execution.allow_prefix_reuse;

                std::int32_t reused    = 0;
                std::int32_t first_tok = 0;
                double prefill_ms      = 0.0;
                batched_runner_->prefill_into_slot(b, prompt, allow_reuse, sampling, reused,
                                                   first_tok, prefill_ms);

                sl.result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
                ++local_.requests;
                local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);
                local_.computed_prefill_tokens += static_cast<std::uint64_t>(n - reused);
                local_.prefill_seconds += prefill_ms / 1000.0;

                if (rq->streaming()) {
                    Event start;
                    start.kind  = Event::Kind::Start;
                    start.start = GenerationStart{rq->summary, static_cast<std::uint32_t>(reused)};
                    rq->push(std::move(start));
                }

                sl.t_first                         = Clock::now();
                sl.t_decode                        = sl.t_first;
                sl.result.timings.prefill_seconds  = prefill_ms / 1000.0;
                sl.result.timings.prompt_wall_seconds = seconds_between(sl.t_begin, sl.t_first);
                sl.result.timings.first_token_seconds =
                    rq->preparation.seconds + seconds_between(rq->submitted, sl.t_first);

                sl.pos        = n;
                sl.prev1      = prompt[std::size_t(n - 1)];
                sl.prev2      = n >= 2 ? prompt[std::size_t(n - 2)] : dims::kEosToken;
                sl.next_token = first_tok;
                sl.active     = true;
                ++active_count;

                sl.decision = feed_slot(sl, first_tok);
                sl.skip_anchor_on_control =
                    sl.decision.continuation == text::ContinuationAction::ApplyTargetControl &&
                    sl.decision.accepted_tokens == 0;
                apply_control_if_needed(b, sl);
                if (sl.decision.finished()) {
                    finalize_slot(sl);
                }
            } catch (...) {
                auto err_rq = sl.rq;
                if (sl.active) --active_count;
                sl.reset_slot();
                if (err_rq) err_rq->fail(std::current_exception());
            }
        }

        if (active_count <= 0) {
            publish_stats();
            continue;
        }

        // Collect active slots for ONE batched decode step
        std::vector<model::BatchedSlotInput> step_in;
        step_in.reserve(std::size_t(active_count));
        for (std::int32_t b = 0; b < B_max; ++b) {
            BatchSlot& sl = slots[std::size_t(b)];
            if (!sl.active) continue;
            if (sl.rq->cancelled.load()) {
                sl.decision = sl.output_session->preview_terminal(FinishReason::Cancelled);
                publish_slot(sl, sl.output_session->commit_preview());
                finalize_slot(sl);
                continue;
            }
            const auto remaining = static_cast<std::uint32_t>(sl.effective - sl.generated.size());
            const std::uint32_t model_rem =
                sl.output_session->model_token_budget_remaining(remaining);
            if (model_rem == 0 || sl.pos + 1 > capacity) {
                sl.decision = sl.output_session->preview_terminal(FinishReason::ContextCapacity);
                publish_slot(sl, sl.output_session->commit_preview());
                finalize_slot(sl);
                continue;
            }
            step_in.push_back({b, sl.next_token, sl.pos, sl.prev1, sl.prev2});
        }

        if (step_in.empty()) {
            publish_stats();
            continue;
        }

        const auto t_step0 = Clock::now();
        std::vector<std::int32_t> sampled_tokens;
        try {
            batched_runner_->step_active(step_in, sampled_tokens);
        } catch (...) {
            auto ex = std::current_exception();
            for (const auto& inp : step_in) {
                BatchSlot& sl = slots[std::size_t(inp.slot)];
                auto err_rq   = sl.rq;
                if (sl.active) --active_count;
                sl.reset_slot();
                if (err_rq) err_rq->fail(ex);
            }
            publish_stats();
            continue;
        }
        const double step_sec = seconds_between(t_step0, Clock::now());
        ++local_.decode_steps;
        local_.committed_decode_tokens += static_cast<std::uint64_t>(step_in.size());
        local_.decode_seconds += step_sec;

        for (std::size_t i = 0; i < step_in.size(); ++i) {
            const std::int32_t b = step_in[i].slot;
            BatchSlot& sl        = slots[std::size_t(b)];
            if (!sl.active) continue;
            sl.prev2 = sl.prev1;
            sl.prev1 = sl.next_token;
            sl.pos += 1;
            ++sl.result.speculative.rounds;
            ++sl.result.speculative.plain_steps;

            const TokenId tok = sampled_tokens[i];
            sl.decision       = feed_slot(sl, tok);
            sl.skip_anchor_on_control =
                sl.decision.continuation == text::ContinuationAction::ApplyTargetControl &&
                sl.decision.accepted_tokens == 0;
            if (!sl.skip_anchor_on_control) {
                sl.next_token = tok;
            }
            apply_control_if_needed(b, sl);
            if (sl.decision.finished()) {
                finalize_slot(sl);
            }
        }
        if (local_.decode_steps % 32 == 0) publish_stats();
    }
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    memory.snapshot_occupied    = sessions_->occupied();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes() + sessions_->pinned_bytes();
}

void Engine::Impl::process(RequestState& rq) {
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget =
        rq.options.execution.thinking.disable_thinking_control
            ? std::nullopt
            : rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested   = rq.options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    const MoeRoutingConfig target_moe =
        rq.options.execution.moe_routing.value_or(rt_->options().moe_routing);
    if (!rt_->moe_routing().equivalent_to(target_moe)) {
        rt_->set_moe_routing(target_moe);
        runner_->reset_graphs();
        sessions_->clear();
        named_snapshots_->clear();
        seq_.clear();
        seq_media_.clear();
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    runner_->set_sampling(sampling);

    // Session reuse (named fork_state parent_snapshot OR automatic SessionStore prefix reuse).
    std::int32_t reused          = 0;
    bool skip_prefill_from_xlast = false;
    try {
        if (rq.options.execution.parent_snapshot) {
            const std::string& pid = *rq.options.execution.parent_snapshot;
            const auto* entry      = named_snapshots_->find(pid);
            if (!entry) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "unknown parent_snapshot: " + pid);
            }
            if (static_cast<std::size_t>(entry->position) > prompt.size() ||
                engine::common_prefix(prompt, entry->tokens) <
                    static_cast<std::size_t>(entry->position)) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "prompt does not start with parent_snapshot '" + pid +
                                       "' prefix (" + std::to_string(entry->position) + " tokens)");
            }
            const std::size_t valid_kv_len = std::min(
                seq_.size(),
                static_cast<std::size_t>(std::max<std::int32_t>(0, rt_->position())));
            const std::span<const std::int32_t> current_kv(seq_.data(), valid_kv_len);
            std::size_t old_lcp = engine::common_prefix(current_kv, prompt);
            clamp_media_lcp(seq_media_, rq.prompt.media_spans, old_lcp);
            clamp_media_lcp(rq.prompt.media_spans, seq_media_, old_lcp);
            const auto res = named_snapshots_->restore(*rt_, pid, current_kv.first(old_lcp));
            if (res.kv_intact) {
                reused                  = res.position;
                result.state_restore_ms = res.restore_ms;
                ++local_.snapshot_restores;
                const std::int32_t keep_sessions =
                    old_lcp > 0
                        ? std::min<std::int32_t>(reused, static_cast<std::int32_t>(old_lcp - 1))
                        : 0;
                sessions_->drop_above(keep_sessions);
                rt_->reset_dflash_supplement(
                    std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
                if (n == reused && res.has_x_last) {
                    skip_prefill_from_xlast = true;
                } else if (n > reused && rt_->options().mtp && res.has_x_last) {
                    rt_->prefill_mtp_single_from_x_last(reused - 1, prompt[std::size_t(reused)]);
                } else if (n == reused && !res.has_x_last) {
                    // Snapshot has no cached x_last: fall back to fresh prefill of prompt.
                    reused = 0;
                    rt_->reset_sequence();
                    sessions_->clear();
                }
                if (reused > 0) {
                    spdlog::info("restored parent_snapshot '{}' ({} tokens, x_last={}) in {:.2f} ms",
                                 pid, reused, skip_prefill_from_xlast ? "yes" : "no", res.restore_ms);
                }
            } else {
                rt_->reset_sequence();
                sessions_->clear();
            }
        } else {
            if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
                std::size_t lcp = engine::common_prefix(seq_, prompt);
                clamp_media_lcp(seq_media_, rq.prompt.media_spans, lcp);
                clamp_media_lcp(rq.prompt.media_spans, seq_media_, lcp);
                reused = sessions_->restore_best(*rt_, lcp, prompt.size());
            }
            if (reused == 0) {
                rt_->reset_sequence();
                sessions_->clear();
            } else {
                ++local_.snapshot_restores;
                sessions_->drop_above(reused);
                rt_->reset_dflash_supplement(
                    std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
                spdlog::info("reused {} tokens", reused);
            }
        }
    } catch (const RequestError&) {
        throw;
    } catch (...) {
        rt_->clear_last_rows();
        seq_.clear();
        seq_media_.clear();
        sessions_->clear();
        throw;
    }
    seq_.assign(prompt.begin(), prompt.end());
    seq_media_                  = rq.prompt.media_spans;
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        publish(session.commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        return decision;
    };

    text::OutputDecision decision;
    try {
        // Prefill (+ optional zero-VRAM streaming Vision/Video encoding for uncached media items).
        const auto t_prefill = Clock::now();
        std::vector<std::uint16_t> encoded_vision_embeds;
        std::vector<std::int32_t> uncached_vis_positions;
        model::PrefillMultimodal mm_ctx;
        const model::PrefillMultimodal* mm_ptr = nullptr;
        if (!rq.prompt.media.empty()) {
            if (!rt_->has_vision()) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "loaded checkpoint has no vision encoder weights");
            }
            std::vector<model::VisionGridThw> grids;
            std::vector<std::size_t> uncached_media_indices;
            for (const auto& sp : rq.prompt.media_spans) {
                if (sp.start_token >= reused) {
                    const auto& m = rq.prompt.media.at(sp.media_index);
                    grids.push_back(model::VisionGridThw{m.grid_t, m.grid_h, m.grid_w});
                    uncached_media_indices.push_back(sp.media_index);
                }
            }
            if (!grids.empty()) {
                const auto t_vis = Clock::now();
                if (uncached_media_indices.size() == 1) {
                    const auto& m = rq.prompt.media.at(uncached_media_indices[0]);
                    encoded_vision_embeds =
                        rt_->encode_vision(m.patches_bf16->data(), grids);
                } else {
                    std::size_t total_elems = 0;
                    for (std::size_t idx : uncached_media_indices) {
                        total_elems += rq.prompt.media.at(idx).patches_bf16->size();
                    }
                    std::vector<std::uint16_t> cat_patches;
                    cat_patches.reserve(total_elems);
                    for (std::size_t idx : uncached_media_indices) {
                        const auto& p = *rq.prompt.media.at(idx).patches_bf16;
                        cat_patches.insert(cat_patches.end(), p.begin(), p.end());
                    }
                    encoded_vision_embeds = rt_->encode_vision(cat_patches.data(), grids);
                }
                for (std::int32_t vpos : rq.prompt.vision_token_positions) {
                    if (vpos >= reused) uncached_vis_positions.push_back(vpos);
                }
                const double vis_ms = seconds_between(t_vis, Clock::now()) * 1000.0;
                spdlog::info("vision encoded {} item(s) ({} vision tokens) in {:.1f} ms",
                             grids.size(), uncached_vis_positions.size(), vis_ms);
            }
            mm_ctx.mrope_t                = rq.prompt.mrope_t;
            mm_ctx.mrope_h                = rq.prompt.mrope_h;
            mm_ctx.mrope_w                = rq.prompt.mrope_w;
            mm_ctx.vision_embeds_bf16     = encoded_vision_embeds;
            mm_ctx.vision_token_positions = uncached_vis_positions;
            mm_ptr                        = &mm_ctx;
        }
        model::PrefillHooks hooks;
        const bool allow_reuse =
            rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse;
        hooks.fine_snapshots = allow_reuse;
        hooks.after_chunk = [&](std::int32_t position) {
            if (allow_reuse && position < n) {
                const std::int32_t snap_iv = (position <= engine::kFineSnapshotHorizon)
                    ? engine::kFineSnapshotInterval : engine::kSnapshotInterval;
                if (position % snap_iv == 0) {
                    sessions_->take(*rt_);
                }
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        try {
            if (!skip_prefill_from_xlast) {
                const auto prompt_span = std::span<const std::int32_t>(prompt);
                // Always take a SessionStore snapshot at prompt_len - 1 (even for prompts < 512
                // tokens!) so identical GRPO prompts (G=4..8, mean ~432 tokens) and Turn-2
                // multi-turn repairs achieve ~100% prompt KV+GDN reuse instead of reused=0.
                if (allow_reuse && n >= 2 && reused < n - 1) {
                    rt_->prefill(prompt_span.subspan(std::size_t(reused),
                                                     std::size_t(n - 1 - reused)),
                                 &hooks, prompt[std::size_t(n - 1)], mm_ptr);
                    if (sessions_->newest_position() != n - 1) {
                        sessions_->take(*rt_);  // prompt_len - 1 (exact identical-prompt reuse!)
                    }
                    rt_->prefill(prompt_span.subspan(std::size_t(n - 1), 1), &hooks, std::nullopt,
                                 mm_ptr);
                } else if (reused < n) {
                    rt_->prefill(prompt_span.subspan(std::size_t(reused)), &hooks, std::nullopt,
                                 mm_ptr);
                }
                local_.computed_prefill_tokens += std::uint64_t(n - reused);
                if (allow_reuse && !rt_->options().mtp) {
                    sessions_->take(*rt_);  // prompt end (multi-turn continuation reuse)
                }
            }
        } catch (const PrefillCancelled& cancelled) {
            rt_->clear_last_rows();
            seq_.resize(std::size_t(cancelled.position) + 1);
            std::erase_if(seq_media_, [&](const auto& sp) {
                return sp.end_token > cancelled.position;
            });
            sessions_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }

        if (rq.options.execution.snapshot_tag || rq.options.execution.fork_from_prefix) {
            const std::string tag = rq.options.execution.snapshot_tag.value_or(std::string{});
            const StateSnapshotInfo sinfo = named_snapshots_->save(*rt_, prompt, tag);
            result.snapshot_id            = sinfo.snapshot_id;
        }

        model::StepResult step         = runner_->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        int mtp_available          = step.mtp_count;
        decision                   = feed(std::span<const TokenId>(&anchor, 1));
        bool skip_anchor_on_control =
            decision.continuation == text::ContinuationAction::ApplyTargetControl &&
            decision.accepted_tokens == 0;
        if (!skip_anchor_on_control) {
            seq_.push_back(anchor);
            if (allow_reuse && rt_->options().mtp) {
                sessions_->take(*rt_);  // prompt end after MTP bridge populated ring[(n-1)%16]
            }
        }

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        const auto t_decode = Clock::now();
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) {
                controller_->record_step(timed.width, timed.seconds, 0.0);
            }
            timed.width = 0;
        };
        while (!decision.finished()) {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced;
                if (!skip_anchor_on_control) { forced.push_back(anchor); }
                skip_anchor_on_control = false;
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = runner_->step(token, {});
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                }
                seq_.insert(seq_.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                publish(session.commit_preview());
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(lookup_.propose(
                    seq_, std::span<TokenId>(look.data(), std::size_t(kmax))));
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            const engine::SpecDecision choice =
                controller_->decide(std::min(mtp_available, kmax), look_n, look_p);
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const model::StepResult r =
                runner_->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            const int width = 1 + choice.k;
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(choice.k, r.accepted);
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(choice.k);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(choice.k);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, choice.k, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(choice.k);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(choice.k);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens += std::uint64_t(choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            skip_anchor_on_control =
                decision.continuation == text::ContinuationAction::ApplyTargetControl &&
                decision.accepted_tokens < licensed.size();
            if (skip_anchor_on_control) {
                // licensed[0 .. L-2] were already committed by runner_->step(); licensed[L-1]
                // was NOT committed yet, so omit it from seq_ and skip feeding it before control.
                if (licensed.size() > 1) {
                    seq_.insert(seq_.end(), licensed.begin(), licensed.end() - 1);
                }
            } else {
                seq_.insert(seq_.end(), licensed.begin(), licensed.end());
                anchor = licensed.back();
            }
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
        if (allow_reuse) {
            sessions_->take(*rt_);  // generation end
        }
        rt_->clear_last_rows();
    } catch (...) {
        rt_->clear_last_rows();
        seq_.clear();
        seq_media_.clear();
        sessions_->clear();
        throw;
    }

    result.generated_token_ids = std::move(generated);
    result.finish_reason       = decision.finish_reason;
    result.matched_stop_string = session.matched_stop_string();
    result.tool_calls          = session.take_tool_calls();
    result.tool_call_parse     = session.tool_call_parse_diagnostics();
    result.reasoning_tokens    = session.reasoning_tokens();
    result.thinking            = session.thinking_stats();
    result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(result));
}

StateSnapshotInfo Engine::Impl::create_state_snapshot_on_worker(
    std::optional<text::PreparedText> prompt_opt, std::string snapshot_id,
    std::optional<std::string> parent_snapshot) {
    if (!prompt_opt) {
        if (parent_snapshot) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "parent_snapshot requires messages or prefix_tokens");
        }
        if (rt_->position() <= 0 || static_cast<std::size_t>(rt_->position()) > seq_.size()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "no active sequence state to snapshot (pass messages or prefix_tokens)");
        }
        return named_snapshots_->save(*rt_, seq_, std::move(snapshot_id));
    }

    if (!prompt_opt->media.empty() || !prompt_opt->media_spans.empty()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "named state snapshots do not support multimodal inputs");
    }

    const MoeRoutingConfig target_moe = [&] {
        if (parent_snapshot) {
            if (const auto* entry = named_snapshots_->find(*parent_snapshot)) {
                return entry->moe_routing;
            }
        }
        return rt_->options().moe_routing;
    }();
    if (!rt_->moe_routing().equivalent_to(target_moe)) {
        rt_->set_moe_routing(target_moe);
        runner_->reset_graphs();
        sessions_->clear();
        named_snapshots_->clear();
        seq_.clear();
        seq_media_.clear();
    }

    const std::vector<std::int32_t>& prompt = prompt_opt->token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) {
        throw RequestError(RequestErrorKind::InvalidRequest, "snapshot prefix is empty");
    }
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "snapshot prefix of " + std::to_string(n) +
                               " tokens leaves no room in context " + std::to_string(capacity));
    }

    const auto t_pre_start = Clock::now();
    std::int32_t reused    = 0;
    bool skip_prefill      = false;
    const bool allow_reuse = prompt_opt->allow_prefix_reuse;
    try {
        if (parent_snapshot) {
            const auto* entry = named_snapshots_->find(*parent_snapshot);
            if (!entry) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "unknown parent_snapshot: " + *parent_snapshot);
            }
            if (static_cast<std::size_t>(entry->position) > prompt.size() ||
                engine::common_prefix(prompt, entry->tokens) <
                    static_cast<std::size_t>(entry->position)) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "prefix does not start with parent_snapshot '" +
                                       *parent_snapshot + "'");
            }
            const std::size_t valid_kv_len = std::min(
                seq_.size(),
                static_cast<std::size_t>(std::max<std::int32_t>(0, rt_->position())));
            const std::span<const std::int32_t> current_kv(seq_.data(), valid_kv_len);
            std::size_t old_lcp = engine::common_prefix(current_kv, prompt);
            clamp_media_lcp(seq_media_, prompt_opt->media_spans, old_lcp);
            const auto res =
                named_snapshots_->restore(*rt_, *parent_snapshot, current_kv.first(old_lcp));
            if (res.kv_intact) {
                reused = res.position;
                ++local_.snapshot_restores;
                const std::int32_t keep_sessions =
                    old_lcp > 0
                        ? std::min<std::int32_t>(reused, static_cast<std::int32_t>(old_lcp - 1))
                        : 0;
                sessions_->drop_above(keep_sessions);
                rt_->reset_dflash_supplement(
                    std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
                if (n == reused && res.has_x_last) {
                    skip_prefill = true;
                } else if (n > reused && rt_->options().mtp && res.has_x_last) {
                    rt_->prefill_mtp_single_from_x_last(reused - 1, prompt[std::size_t(reused)]);
                } else if (n == reused && !res.has_x_last) {
                    reused = 0;
                    rt_->reset_sequence();
                    sessions_->clear();
                }
            } else {
                rt_->reset_sequence();
                sessions_->clear();
            }
        } else {
            if (allow_reuse) {
                std::size_t lcp = engine::common_prefix(seq_, prompt);
                clamp_media_lcp(seq_media_, prompt_opt->media_spans, lcp);
                reused = sessions_->restore_best(*rt_, lcp, prompt.size());
            }
            if (reused == 0) {
                rt_->reset_sequence();
                sessions_->clear();
            } else {
                ++local_.snapshot_restores;
                sessions_->drop_above(reused);
                rt_->reset_dflash_supplement(
                    std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
            }
        }
    } catch (const RequestError&) {
        throw;
    } catch (...) {
        rt_->clear_last_rows();
        seq_.clear();
        seq_media_.clear();
        sessions_->clear();
        throw;
    }
    seq_.assign(prompt.begin(), prompt.end());
    seq_media_ = prompt_opt->media_spans;

    StateSnapshotInfo info;
    double prefill_ms = 0.0;
    try {
        if (!skip_prefill) {
            model::PrefillHooks hooks;
            hooks.fine_snapshots = allow_reuse;
            if (allow_reuse) {
                hooks.after_chunk = [&](std::int32_t position) {
                    if (position < n) {
                        const std::int32_t snap_iv = (position <= engine::kFineSnapshotHorizon)
                                                         ? engine::kFineSnapshotInterval
                                                         : engine::kSnapshotInterval;
                        if (position % snap_iv == 0) sessions_->take(*rt_);
                    }
                };
            }
            const auto prompt_span = std::span<const std::int32_t>(prompt);
            if (allow_reuse && n >= 2 && reused < n - 1) {
                rt_->prefill(prompt_span.subspan(std::size_t(reused),
                                                 std::size_t(n - 1 - reused)),
                             &hooks, prompt[std::size_t(n - 1)], nullptr);
                if (sessions_->newest_position() != n - 1) sessions_->take(*rt_);
                rt_->prefill(prompt_span.subspan(std::size_t(n - 1), 1), &hooks, std::nullopt,
                             nullptr);
            } else if (reused < n) {
                rt_->prefill(prompt_span.subspan(std::size_t(reused)), &hooks, std::nullopt,
                             nullptr);
            }
            local_.computed_prefill_tokens += std::uint64_t(n - reused);
            if (allow_reuse && !rt_->options().mtp) {
                sessions_->take(*rt_);
            }
        }
        prefill_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_pre_start).count();
        info = named_snapshots_->save(*rt_, seq_, std::move(snapshot_id));
    } catch (...) {
        rt_->clear_last_rows();
        seq_.clear();
        seq_media_.clear();
        sessions_->clear();
        throw;
    }
    info.reused_tokens     = static_cast<std::uint32_t>(reused);
    info.prefilled_tokens  = static_cast<std::uint32_t>(n - reused);
    info.prefill_ms        = prefill_ms;
    return info;
}

std::vector<StateSnapshotInfo> Engine::Impl::list_state_snapshots_on_worker() const {
    return named_snapshots_->list();
}

bool Engine::Impl::delete_state_snapshot_on_worker(std::string_view snapshot_id) {
    return named_snapshots_->erase(snapshot_id);
}

void Engine::Impl::clear_state_snapshots_on_worker() { named_snapshots_->clear(); }

TokenLogprobsResult Engine::Impl::compute_token_logprobs_on_worker(
    std::vector<TokenId> token_ids, std::int32_t start_idx,
    std::optional<MoeRoutingConfig> moe_routing, float temperature, std::int32_t top_k) {
    const auto t0 = Clock::now();
    if (token_ids.size() < 2) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "token_logprobs requires at least 2 token_ids");
    }
    if (token_ids.size() > static_cast<std::size_t>(rt_->options().max_context)) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "token_ids exceeds max_context");
    }
    const auto n = static_cast<std::int32_t>(token_ids.size());
    if (start_idx < 1 || start_idx >= n) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "start_idx must be in [1, len(token_ids) - 1]");
    }
    for (const TokenId id : token_ids) {
        if (id < 0 || id >= dims::kVocab) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "token_ids element out of vocabulary range");
        }
    }

    const MoeRoutingConfig target_moe = moe_routing.value_or(rt_->options().moe_routing);
    if (!rt_->moe_routing().equivalent_to(target_moe)) {
        rt_->set_moe_routing(target_moe);
        runner_->reset_graphs();
        sessions_->clear();
        named_snapshots_->clear();
        seq_.clear();
        seq_media_.clear();
    }

    std::int32_t reused           = 0;
    const std::int32_t num_scored = n - start_idx;
    std::vector<float> out_lp(std::size_t(num_scored), 0.0f);
    try {
        // Reuse prefix up to start_idx - 1 (since we need logits starting at position start_idx - 1).
        std::size_t lcp = engine::common_prefix(seq_, token_ids);
        clamp_media_lcp(seq_media_, {}, lcp);
        reused = sessions_->restore_best(*rt_, lcp, static_cast<std::size_t>(start_idx));
        if (reused == 0) {
            rt_->reset_sequence();
            sessions_->clear();
        } else {
            ++local_.snapshot_restores;
            sessions_->drop_above(reused);
            rt_->reset_dflash_supplement(
                std::span<const std::int32_t>(token_ids).subspan(0, std::size_t(reused)));
        }
        seq_.assign(token_ids.begin(), token_ids.end());
        seq_media_.clear();

        const std::int32_t prefix_end = start_idx - 1;
        const auto tok_span           = std::span<const std::int32_t>(token_ids);
        if (reused < prefix_end) {
            model::PrefillHooks pre_hooks;
            pre_hooks.fine_snapshots = true;
            pre_hooks.after_chunk = [&](std::int32_t pos) {
                if (pos < prefix_end) {
                    const std::int32_t iv = (pos <= engine::kFineSnapshotHorizon)
                                                ? engine::kFineSnapshotInterval
                                                : engine::kSnapshotInterval;
                    if (pos % iv == 0) sessions_->take(*rt_);
                }
            };
            rt_->prefill(tok_span.subspan(std::size_t(reused), std::size_t(prefix_end - reused)),
                         &pre_hooks, token_ids[std::size_t(prefix_end)], nullptr);
            if (sessions_->newest_position() != prefix_end) {
                sessions_->take(*rt_);  // prompt-end-1 reuse for GRPO G=8 rollouts!
            }
        }

        const std::int32_t max_rows = rt_->options().logit_rows;
        DeviceBuffer d_ref(sizeof(int32_t) * std::size_t(max_rows));
        DeviceBuffer d_lp(sizeof(float) * std::size_t(max_rows));
        DeviceBuffer d_arg(sizeof(int32_t) * std::size_t(max_rows));
        const std::size_t max_rows_sz = static_cast<std::size_t>(max_rows);
        std::vector<int32_t> h_ref(max_rows_sz);

        model::PrefillHooks score_hooks;
        score_hooks.on_logits = [&](int32_t pos0, int32_t rows, const float* logits) {
            for (int32_t r = 0; r < rows; ++r) {
                h_ref[std::size_t(r)] = token_ids[std::size_t(pos0 + r + 1)];
            }
            CUDA_CHECK(cudaMemcpyAsync(d_ref.p, h_ref.data(), sizeof(int32_t) * std::size_t(rows),
                                       cudaMemcpyHostToDevice, rt_->stream()));
            model::step_log_softmax_gather(logits, rows, dims::kVocab,
                                           static_cast<const int32_t*>(d_ref.p), 1,
                                           static_cast<float*>(d_lp.p),
                                           static_cast<int32_t*>(d_arg.p), rt_->stream(),
                                           temperature, top_k);
            CUDA_CHECK(cudaMemcpyAsync(out_lp.data() + std::size_t(pos0 - prefix_end), d_lp.p,
                                       sizeof(float) * std::size_t(rows), cudaMemcpyDeviceToHost,
                                       rt_->stream()));
            CUDA_CHECK(cudaStreamSynchronize(rt_->stream()));
        };
        // Prefill positions [start_idx - 1, n - 1) -> produces logits for predicting token_ids[start_idx .. n - 1].
        rt_->prefill(tok_span.subspan(std::size_t(prefix_end), std::size_t(num_scored)),
                     &score_hooks, token_ids[std::size_t(n - 1)], nullptr);
        local_.computed_prefill_tokens += std::uint64_t((n - 1) - reused);
        rt_->clear_last_rows();
    } catch (...) {
        rt_->clear_last_rows();
        seq_.clear();
        seq_media_.clear();
        sessions_->clear();
        throw;
    }

    TokenLogprobsResult res;
    res.token_ids     = std::move(token_ids);
    res.logprobs      = std::move(out_lp);
    res.start_idx     = start_idx;
    res.reused_tokens = static_cast<std::uint32_t>(reused);
    res.elapsed_ms    = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state,
         std::function<bool()> expire_queued = {})
        : engine(std::move(engine_impl)),
          state(std::move(request_state)),
          expire_if_queued(std::move(expire_queued)) {}

    ~Impl() {
        if (!consumed) {
            state->cancelled.store(true);
            if (expire_if_queued) (void)expire_if_queued();
        }
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    std::function<bool()> expire_if_queued;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
            }
            if (st.done) break;
            const auto poll_until = Clock::now() + std::chrono::milliseconds(20);
            const bool queued     = !st.dequeued.load(std::memory_order_acquire);
            const auto wake_at =
                (queued && st.deadline < poll_until) ? st.deadline : poll_until;
            st.cv.wait_until(lock, wake_at, [&] { return st.done || !st.events.empty(); });
            if (!st.done && st.events.empty()) {
                const bool expired = !st.dequeued.load(std::memory_order_acquire) &&
                                     st.deadline != Clock::time_point::max() &&
                                     Clock::now() >= st.deadline;
                lock.unlock();
                if (expired && impl_->expire_if_queued && impl_->expire_if_queued()) {
                    throw RequestError(RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting in the queue");
                }
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    std::function<bool()> expire_queued;
    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget =
            state->options.execution.thinking.disable_thinking_control
                ? std::nullopt
                : state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(state), std::move(expire_queued)));
    }
    std::weak_ptr<Engine::Impl> weak_impl  = impl_;
    std::weak_ptr<RequestState> weak_state = state;
    expire_queued = [weak_impl = std::move(weak_impl),
                     weak_state = std::move(weak_state)]() {
        auto eng = weak_impl.lock();
        auto req = weak_state.lock();
        return eng && req && eng->expire_if_queued(req);
    };
    auto handle_impl = std::make_unique<GenerationHandle::Impl>(
        impl_, state, std::move(expire_queued));
    impl_->enqueue(std::move(state));
    return GenerationHandle(std::move(handle_impl));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

StateSnapshotInfo Engine::create_state_snapshot(std::optional<PreparedPrompt> prompt,
                                                std::string snapshot_id,
                                                std::optional<std::string> parent_snapshot) {
    std::optional<text::PreparedText> text_opt;
    if (prompt) {
        if (!*prompt) throw std::invalid_argument("prepared prompt is empty");
        text_opt = std::move(prompt->impl_->text);
        prompt->impl_.reset();
    }
    StateSnapshotInfo info;
    impl_->run_control([&] {
        info = impl_->create_state_snapshot_on_worker(std::move(text_opt), std::move(snapshot_id),
                                                      std::move(parent_snapshot));
    });
    return info;
}

std::vector<StateSnapshotInfo> Engine::list_state_snapshots() const {
    std::vector<StateSnapshotInfo> out;
    impl_->run_control([&] { out = impl_->list_state_snapshots_on_worker(); });
    return out;
}

bool Engine::delete_state_snapshot(std::string_view snapshot_id) {
    bool erased = false;
    impl_->run_control([&] { erased = impl_->delete_state_snapshot_on_worker(snapshot_id); });
    return erased;
}

void Engine::clear_state_snapshots() {
    impl_->run_control([&] { impl_->clear_state_snapshots_on_worker(); });
}

TokenLogprobsResult Engine::compute_token_logprobs(std::vector<TokenId> token_ids,
                                                   std::int32_t start_idx,
                                                   std::optional<MoeRoutingConfig> moe_routing,
                                                   float temperature, std::int32_t top_k) {
    TokenLogprobsResult out;
    impl_->run_control([&] {
        out = impl_->compute_token_logprobs_on_worker(std::move(token_ids), start_idx,
                                                      std::move(moe_routing), temperature, top_k);
    });
    return out;
}

const EngineOptions& Engine::options() const { return impl_->options; }

std::uint32_t Engine::config_max_position_embeddings() const {
    std::lock_guard lock(impl_->mu);
    return impl_->config_max_position_embeddings;
}

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    stats.active_request   = impl_->active;
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine
