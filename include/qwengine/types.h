// Modified for qwengine from cinference:include/ninfer/types.h @ 383e5db. See NOTICE.
// qwengine changes: text-only single-request API for Qwen4-35B-A3B (direct safetensors loading,
// GPU-resident NVFP4 MoE experts, RAM/mmap FP8 PLE table, MTP + prompt-lookup speculation).

#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwengine {

using TokenId = std::int32_t;

// QSA KV cache storage per token per layer: K8V8 (E4M3 K and V, 1032 B, default), K8V4 (E4M3 K,
// 4-bit V, 804 B), BF16 (2048 B).
enum class KvCacheStorage : std::uint8_t {
    K8V8,
    K8V4,
    BF16,
};

[[nodiscard]] constexpr std::string_view kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::K8V8:
        return "k8v8";
    case KvCacheStorage::K8V4:
        return "k8v4";
    case KvCacheStorage::BF16:
        return "bf16";
    }
    return {};
}

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    Lookup,
    Auto,
};

// Execution strategy for host-offloaded MoE layers on GPUs with < 24 GiB VRAM (e.g. 16 GiB
// RTX 4070 Ti Super). Ignored when all 40 MoE layers fit in VRAM.
//   Auto   : Hybrid on AVX-512 BF16 hosts (e.g. Ryzen 9 7950X3D), Cache otherwise
//   Cache  : Dynamic GPU LRU expert cache + async PCIe 4.0 DMA staging (bit-exact GPU math)
//   Cpu    : AVX-512 BF16 multi-threaded CPU GEMV directly from pinned DDR5 RAM (zero PCIe weight traffic)
//   Hybrid : Dynamic GPU hot-expert LRU cache (2-hit admission) + parallel CPU AVX-512 GEMV for cold misses
enum class MoeOffloadMode : std::uint8_t {
    Auto,
    Cache,
    Cpu,
    Hybrid,
};

[[nodiscard]] constexpr std::string_view moe_offload_mode_name(MoeOffloadMode mode) noexcept {
    switch (mode) {
    case MoeOffloadMode::Auto:
        return "auto";
    case MoeOffloadMode::Cache:
        return "cache";
    case MoeOffloadMode::Cpu:
        return "cpu";
    case MoeOffloadMode::Hybrid:
        return "hybrid";
    }
    return {};
}

[[nodiscard]] constexpr std::string_view speculative_backend_name(SpeculativeBackend b) noexcept {
    switch (b) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::Lookup:
        return "lookup";
    case SpeculativeBackend::Auto:
        return "auto";
    }
    return {};
}

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::Auto;
    // Upper bounds per source: MTP 1..3 drafts, prompt lookup 1..7 drafts. Zero = source maximum.
    std::uint32_t max_mtp_drafts    = 0;
    std::uint32_t max_lookup_drafts = 0;
};

struct MoeRoutingConfig {
    // Fixed top-k when entropy gating is disabled (0 = inherit model config.json num_experts_per_tok,
    // or explicit 8..16 override).
    std::int32_t top_k = 0;
    // Entropy-gated adaptive routing: when entropy_threshold >= 0 and H(p) >= entropy_threshold,
    // route to entropy_boost_k experts; otherwise route to entropy_base_k experts (with zero extra
    // weight reads on inactive slots).
    std::int32_t entropy_base_k  = 8;
    std::int32_t entropy_boost_k = 8;
    float entropy_threshold      = -1.0F;

    [[nodiscard]] constexpr bool is_explicit() const noexcept {
        return top_k != 0 || entropy_threshold >= 0.0F;
    }
    [[nodiscard]] constexpr bool entropy_enabled() const noexcept {
        return entropy_threshold >= 0.0F && entropy_boost_k > entropy_base_k;
    }
    [[nodiscard]] constexpr std::int32_t effective_base_k() const noexcept {
        return entropy_threshold >= 0.0F ? entropy_base_k : (top_k > 0 ? top_k : 8);
    }
    [[nodiscard]] constexpr std::int32_t effective_max_k() const noexcept {
        return entropy_threshold >= 0.0F
                   ? (entropy_boost_k > entropy_base_k ? entropy_boost_k : entropy_base_k)
                   : (top_k > 0 ? top_k : 8);
    }
    [[nodiscard]] constexpr bool equivalent_to(const MoeRoutingConfig& other) const noexcept {
        return effective_base_k() == other.effective_base_k() &&
               effective_max_k() == other.effective_max_k() &&
               entropy_enabled() == other.entropy_enabled() &&
               (!entropy_enabled() || entropy_threshold == other.entropy_threshold);
    }
    [[nodiscard]] friend constexpr bool operator==(const MoeRoutingConfig&,
                                                   const MoeRoutingConfig&) noexcept = default;
};

struct MoeRoutingResolution {
    MoeRoutingConfig config{};
    bool invalid_env_topk         = false;
    bool invalid_env_entropy_topk = false;
};

// Resolves MoE routing with precedence:
//   1. Explicit CLI/API override (`requested.top_k != 0` or `requested.entropy_threshold >= 0`)
//   2. Environment overrides (`QWENGINE_MOE_TOPK`, `QWENGINE_MOE_ENTROPY_TOPK`)
//   3. Model `config.json` default (`num_experts_per_tok` in [8..16])
[[nodiscard]] inline MoeRoutingResolution
resolve_moe_routing(const MoeRoutingConfig& requested, std::int32_t model_top_k,
                    const char* env_topk = nullptr, const char* env_entropy_topk = nullptr) {
    if (model_top_k < 8 || model_top_k > 16) {
        throw std::invalid_argument("resolve_moe_routing: model_top_k must be in [8, 16]");
    }
    if (requested.top_k != 0 && (requested.top_k < 8 || requested.top_k > 16)) {
        throw std::invalid_argument("resolve_moe_routing: top_k must be 0 or in [8, 16]");
    }
    if (requested.entropy_threshold >= 0.0F) {
        if (!std::isfinite(requested.entropy_threshold) || requested.entropy_base_k < 1 ||
            requested.entropy_base_k > 16 || requested.entropy_boost_k < requested.entropy_base_k ||
            requested.entropy_boost_k > 16) {
            throw std::invalid_argument(
                "resolve_moe_routing: entropy bounds invalid (expected 1<=base<=boost<=16, finite threshold>=0)");
        }
    }

    MoeRoutingResolution res;
    res.config = requested;

    if (!requested.is_explicit()) {
        if (env_topk && *env_topk) {
            int k      = 0;
            char extra = '\0';
            if (std::sscanf(env_topk, "%d%c", &k, &extra) == 1 && k >= 8 && k <= 16) {
                res.config.top_k = k;
            } else {
                res.invalid_env_topk = true;
            }
        }
        if (env_entropy_topk && *env_entropy_topk) {
            int base = 0, boost = 0;
            float thresh = -1.0F;
            char extra   = '\0';
            if (std::sscanf(env_entropy_topk, "%d,%d,%f%c", &base, &boost, &thresh, &extra) == 3 &&
                base >= 1 && base <= 16 && boost >= base && boost <= 16 &&
                std::isfinite(thresh) && thresh >= 0.0F) {
                res.config.entropy_base_k    = base;
                res.config.entropy_boost_k   = boost;
                res.config.entropy_threshold = thresh;
            } else {
                res.invalid_env_entropy_topk = true;
            }
        }
    }

    if (res.config.top_k == 0) {
        res.config.top_k = model_top_k;
    }
    if (res.config.entropy_threshold < 0.0F) {
        res.config.entropy_base_k  = res.config.top_k;
        res.config.entropy_boost_k = res.config.top_k;
    }
    return res;
}

struct EngineOptions {
    std::filesystem::path model_dir;
    // Optional overlay .safetensors file (overrides base dense BF16 and/or NVFP4 routed expert
    // tensors matching base name, dtype, and shape).
    std::filesystem::path overlay_path;
    // Optional DFlash2 block-diffusion draft checkpoint directory.
    // When set with backend=Auto or backend=DFlash, DFlash2 replaces MTP.
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head = true;
    // Optional recurrent-depth middle-block loop adapter directory (e.g. Looped-Qwen4-35B-A3B).
    std::filesystem::path loop_dir;
    std::int32_t loop_depth = 0;  // 0 = adapter default, 1 = off, 2..3 = core loop passes
    std::optional<float> loop_cd_omega;
    std::optional<bool> loop_cd_ref_first;
    // Empty selects <model_dir>/tokenizer-compat/chat_template.jinja (or <model_dir>/chat_template.jinja).
    std::filesystem::path chat_template_path;
    int device                         = 0;
    std::uint32_t max_context          = 131072;
    std::uint32_t max_pending_requests = 8;
    // Maximum concurrent sequences in single-weight batched decode (1 = default B=1 path, 2..8 = Blackwell continuous batching, MTP off).
    std::int32_t max_batch             = 1;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 4096;
    KvCacheStorage kv_cache            = KvCacheStorage::K8V8;
    SpeculativeOptions speculative;
    bool use_cuda_graph      = true;
    int read_threads         = 8;  // parallel safetensors loader threads
    // Hybrid VRAM/RAM MoE offload controls (for 16 GiB GPUs such as RTX 4070 Ti Super):
    //   gpu_moe_layers  : -1 = auto-fit available VRAM, 0..40 = explicit GPU-resident layers
    //   expert_cache_mb : -1 = auto (~900 MiB in cache/hybrid, ~436 MiB in cpu), 0 = disable cache
    //   moe_offload     : auto|cache|cpu|hybrid
    //   cpu_threads     : 0 = auto physical cores (e.g. 16 on 7950X3D)
    std::int32_t gpu_moe_layers  = -1;
    std::int32_t expert_cache_mb = -1;
    MoeOffloadMode moe_offload   = MoeOffloadMode::Auto;
    std::int32_t cpu_threads     = 0;
    // Configurable / entropy-gated adaptive MoE routing (default fixed top-8).
    MoeRoutingConfig moe_routing;
    // Validation mode: BF16 copies of every FP8-row dense matrix.
    bool dense_bf16          = false;
    // Selective BF16: layers [dense_bf16_from..39] + final_mixer + lm_head stored as pure BF16 (999=off).
    std::int32_t dense_bf16_from = 999;
    // Host-mapped 2 MiB hugepage pinned QSA KV (keeps indexers in VRAM; unlocks 1M context in <1 GiB VRAM).
    bool kv_host             = false;
    // Hybrid tiered KV: keep first N tokens in full-speed VRAM and spill >=N to 2 MiB hugepage host RAM (0 = all host when kv_host).
    std::uint32_t kv_vram_tokens = 0;
    std::uint32_t snapshots  = 6;
    // Default seed for requests that do not set SamplingOverrides::seed. Unset = random per
    // request (drawn once at submit and reported in ResolvedSamplingParameters).
    std::optional<std::uint64_t> seed;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Qwen4-35B-A3B recommended defaults (matching generation_config.json).
inline constexpr ModelSamplingDefaults kQwen4SamplingDefaults{
    SamplingPreset{1.0F, 20, 0.95F, 0.0F, 0.0F, 0.0F},
    SamplingPreset{0.7F, 20, 0.8F, 0.0F, 1.5F, 0.0F},
};

// std::nullopt means "use the model/mode default"; explicit zero is a real override
// (temperature=0 selects exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 20;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the thinking phase remains open.
    // Omitted means unlimited. Injected control tokens consume the total output budget but not
    // this model-origin budget.
    std::optional<std::uint32_t> budget;
    // Harvest-only bypass: when true, disables all synthetic </think> control interventions
    // (premature-EOS recovery, loop guard, semantic stagnation, soft-landing close, and budget
    // close) so the raw policy runs uninterrupted.
    bool disable_thinking_control = false;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    // Optional per-request MoE routing override (top_k / entropy-gated adaptive top-k).
    std::optional<MoeRoutingConfig> moe_routing;
    // Optional named state fork controls:
    //   parent_snapshot : restore named snapshot before decoding/prefilling suffix
    //   snapshot_tag    : save prompt-end state under this named snapshot tag
    //   fork_from_prefix: save prompt-end state under an auto-generated snapshot id if snapshot_tag empty
    std::optional<std::string> parent_snapshot;
    std::optional<std::string> snapshot_tag;
    bool fork_from_prefix = false;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Bounds only Qwen's emitted function-name grammar.
    std::uint32_t tool_name_max_length = 128;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Model-origin structured output. Protocol adapters own any wire-level call identifier.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

// Terminal interpretation of model-origin tool-call markup. Parameter schemas guide JSON
// normalization but do not validate the call; only a structure/identity failure can return a
// complete marker region to ordinary content.
enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

// Wire-independent conversation roles. The frontend lowers Developer to the template's system
// role.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

struct MediaItem {
    MediaKind kind = MediaKind::Image;
    // Preprocessed patch tensor in Qwen4 merge-block layout:
    // BF16 raw uint16 bits of shape [grid_t * grid_h * grid_w, 1536].
    std::shared_ptr<const std::vector<std::uint16_t>> patches_bf16;
    std::int32_t grid_t = 0;
    std::int32_t grid_h = 0;
    std::int32_t grid_w = 0;
    // Midpoint timestamps (seconds) for each temporal slice (size == grid_t for Video).
    std::vector<float> frame_timestamps;
    // Content fingerprint used to keep KV prefix reuse strictly sound across multimodal turns.
    std::uint64_t content_hash = 0;
};

enum class ChatPartKind : std::uint8_t {
    Text,
    Image,
    Video,
};

struct ChatPart {
    ChatPartKind kind       = ChatPartKind::Text;
    std::string text;
    std::size_t media_index = 0;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string content;
    // Optional ordered multimodal parts; when non-empty, supersedes `content` during rendering.
    std::vector<ChatPart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

// Full OpenAI-style enum. The Qwen4 template accepts xhigh, high (default), low and off;
// None ("none" / "off") disables thinking; other values are rejected by the frontend.
enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "off";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

[[nodiscard]] constexpr std::optional<ReasoningEffort>
parse_reasoning_effort(std::string_view name) noexcept {
    if (name == "none" || name == "off") return ReasoningEffort::None;
    for (auto e : {ReasoningEffort::Minimal, ReasoningEffort::Low, ReasoningEffort::Medium,
                   ReasoningEffort::High, ReasoningEffort::XHigh, ReasoningEffort::Max}) {
        if (reasoning_effort_name(e) == name) {
            return e;
        }
    }
    return std::nullopt;
}

struct PromptOptions {
    // Unset typed fields leave template defaults intact (thinking on, high, preserve on).
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    // JSON object of extra template parameters.
    std::string chat_template_kwargs_json;
    // One JSON object per tool (OpenAI {"type":"function","function":{...}} form).
    std::vector<std::string> tool_jsons;
    // When false, omits the trailing assistant generation prompt (e.g. for system-only snapshots).
    bool add_generation_prompt = true;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
    std::vector<MediaItem> media;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidRequest,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    std::uint32_t prompt_tokens = 0;
};

struct PromptPreparationStats {
    double seconds          = 0.0;
    double render_seconds   = 0.0;
    double tokenize_seconds = 0.0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// Published once before any OutputDelta, after the snapshot-reuse choice.
struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested) : requested_(std::move(requested)) {}

    [[nodiscard]] bool requested() const { return requested_ && requested_(); }

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to host-side prompt preparation. Empty values = unbounded.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

struct GenerationTimings {
    double prepare_seconds         = 0.0;
    double first_token_seconds     = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend     = SpeculativeBackend::None;
    std::uint64_t rounds           = 0;
    std::uint64_t mtp_rounds       = 0;
    std::uint64_t lookup_rounds    = 0;
    std::uint64_t drafted_tokens   = 0;
    std::uint64_t accepted_tokens  = 0;
    std::uint64_t mtp_drafted      = 0;
    std::uint64_t mtp_accepted     = 0;
    std::uint64_t lookup_drafted   = 0;
    std::uint64_t lookup_accepted  = 0;
    std::uint64_t plain_steps      = 0;
    std::vector<std::uint64_t> accepted_per_position;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool applied                        = false;
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    // Prompt tokens restored from a session snapshot / reused KV instead of prefilled.
    std::uint32_t reused_prompt_tokens = 0;
    // Named snapshot id created for this request (when snapshot_tag / fork_from_prefix was set).
    std::optional<std::string> snapshot_id;
    // Milliseconds spent restoring a named fork snapshot (0 when none).
    double state_restore_ms = 0.0;
    GenerationTimings timings;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
};

struct StateSnapshotInfo {
    std::string snapshot_id;
    std::int32_t position          = 0;
    std::uint32_t reused_tokens    = 0;
    std::uint32_t prefilled_tokens = 0;
    std::string storage;  // "vram" or "pinned_ram"
    std::size_t snapshot_bytes     = 0;
    double prefill_ms              = 0.0;
    double snapshot_ms             = 0.0;
};

struct TokenLogprobsResult {
    std::vector<TokenId> token_ids;
    // log P(token_ids[i] | token_ids[0..i-1]) for i in [start_idx, token_ids.size()).
    std::vector<float> logprobs;
    std::int32_t start_idx      = 1;
    std::uint32_t reused_tokens = 0;
    double elapsed_ms           = 0.0;
};

struct MemorySummary {
    int device                       = 0;
    std::uint32_t max_context        = 0;
    KvCacheStorage kv_cache          = KvCacheStorage::K8V8;
    std::size_t device_total_bytes   = 0;
    std::size_t device_free_at_start = 0;
    std::size_t dense_weight_bytes   = 0;
    std::size_t expert_weight_bytes  = 0;
    std::size_t state_bytes          = 0;
    std::size_t workspace_bytes      = 0;
    std::size_t host_embed_bytes     = 0;
    std::size_t ple_table_bytes      = 0;
    std::size_t host_pinned_bytes    = 0;
    std::uint32_t snapshot_slots     = 0;
    std::uint32_t snapshot_occupied  = 0;
};

// Monotonic counters plus derived rates since engine start (consumers diff two snapshots for
// interval values of the counters).
struct RuntimeStats {
    std::uint64_t requests                = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;  // snapshot/KV-reused prompt tokens
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_steps            = 0;  // verify/decode graph launches
    double prefill_seconds                = 0.0;
    double decode_seconds                 = 0.0;
    // Speculation: drafted/accepted tokens and rounds per source; accepted per round =
    // accepted / rounds (0 when no rounds).
    std::uint64_t mtp_rounds                 = 0;
    std::uint64_t mtp_drafted_tokens         = 0;
    std::uint64_t mtp_accepted_tokens        = 0;
    std::uint64_t lookup_rounds              = 0;
    std::uint64_t lookup_drafted_tokens      = 0;
    std::uint64_t lookup_accepted_tokens     = 0;
    double accepted_tokens_per_round_mtp     = 0.0;
    double accepted_tokens_per_round_lookup  = 0.0;
    // PLE n-gram table lookups served from host RAM/mmap.
    std::uint64_t ple_lookups       = 0;
    std::uint64_t snapshot_restores = 0;
    std::uint32_t waiting_requests  = 0;
    bool active_request             = false;
};

// Engine construction failure caused by machine resources (VRAM, pinned/host RAM, files).
// Applications exit with exit_code() (2 by default) after printing what().
class StartupError final : public std::runtime_error {
public:
    explicit StartupError(std::string message, int exit_code = 2)
        : std::runtime_error(std::move(message)), exit_code_(exit_code) {}

    [[nodiscard]] int exit_code() const noexcept { return exit_code_; }

private:
    int exit_code_;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    std::filesystem::path model_dir;
    double load_seconds                = 0.0;
    std::uint64_t bytes_read           = 0;
    std::uint64_t host_to_device_bytes = 0;
};

}  // namespace qwengine
