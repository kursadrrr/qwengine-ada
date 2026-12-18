// Modified for qwengine from cinference:src/serve/request.h @ 383e5db. See NOTICE.
// qwengine changes: text-only content, no cache boundaries, media sources or continuation mode.
#pragma once

#include <qwengine/types.h>

// Internal, wire-format-independent representation of a generation request. The OpenAI chat
// schema maps into this value; translate.cpp then produces the public PromptInput and
// RequestOptions consumed by Engine.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::serve {

// A structured API error mapped onto an error object + HTTP status.
struct ApiError {
    int status       = 400;
    std::string type = "invalid_request_error";
    std::string message;
    std::string param; // optional
    std::string code;  // optional
};

class ApiException : public std::runtime_error {
public:
    explicit ApiException(ApiError error)
        : std::runtime_error(error.message), error_(std::move(error)) {}

    [[nodiscard]] const ApiError& error() const noexcept { return error_; }

private:
    ApiError error_;
};

// Server-side context needed while parsing/validating a request.
struct RequestLimits {
    int default_max_tokens = 8192;
};

enum class ContentPartKind : std::uint8_t {
    Text,
    ImageUrl,
    VideoUrl,
    VideoFrames,
};

struct ContentPart {
    ContentPartKind kind = ContentPartKind::Text;
    std::string text;
    std::string media_url;               // data: URI, file://, /path, or http(s)://
    std::vector<std::string> frame_urls; // for ContentPartKind::VideoFrames
    std::optional<double> video_fps;     // optional fps override for video parts
    std::string type_raw;                // original wire "type" string for diagnostics
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string input_schema_json;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ToolChoiceMode {
    Auto,
    None,
};

struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
};

struct ChatTurn {
    ChatRole role = ChatRole::User;
    std::vector<ContentPart> content; // ordered parts; may be empty when wire content is empty
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id; // populated for role=tool
    // Optional protocol assertion for a tool result, verified against the function identified by
    // tool_call_id before the Engine sees the history.
    std::optional<std::string> tool_result_name;
    std::string reasoning_content; // assistant thinking carried across turns
};

// Sampling overrides that have an executable Engine meaning.
struct SamplingParams {
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<double> min_p;
    std::optional<int> top_k;
    std::optional<double> presence_penalty;
    std::optional<double> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

struct GenerationRequest {
    std::vector<ChatTurn> messages;
    std::vector<ToolDefinition> tools;
    std::size_t tool_name_max_length = 64;
    ToolChoice tool_choice;
    std::vector<std::string> stop_strings;
    bool stop_strings_apply_to_reasoning = false;
    int max_tokens                       = 0; // resolved budget; zero means immediate output limit
    std::optional<bool> enable_thinking;      // unset => use the server default
    std::optional<std::uint32_t> thinking_budget;
    bool disable_thinking_control = false;    // harvest-only bypass of synthetic </think> injection
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    SamplingParams sampling;
    // Optional per-request MoE routing override and named state forking controls.
    std::optional<MoeRoutingConfig> moe_routing;
    std::optional<std::string> parent_snapshot;
    std::optional<std::string> snapshot_tag;
    bool fork_from_prefix = false;

    [[nodiscard]] bool uses_tools() const noexcept {
        return !tools.empty() && tool_choice.mode != ToolChoiceMode::None;
    }

    [[nodiscard]] bool has_tool_history() const noexcept {
        for (const ChatTurn& message : messages) {
            if (!message.tool_calls.empty() || message.role == ChatRole::Tool) { return true; }
        }
        return false;
    }
};

} // namespace qwengine::serve
