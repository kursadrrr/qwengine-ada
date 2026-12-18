// Native OpenAI Responses API (/v1/responses) response & SSE encoder for qwengine-ada.
#include "serve/openai_responses.h"

#include "serve/openai_common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qwengine::serve {
namespace {

using Json = nlohmann::json;

bool is_incomplete_outcome(const GenerationOutcome& outcome) noexcept {
    if (!outcome.tool_calls.empty()) { return false; }
    return outcome.finish_reason == qwengine::FinishReason::OutputLimit ||
           outcome.finish_reason == qwengine::FinishReason::ContextCapacity;
}

Json responses_usage_json(const GenerationOutcome& outcome) {
    const int input_tokens     = std::max(0, outcome.prompt_tokens);
    const int output_tokens    = std::max(0, outcome.completion_tokens);
    const int cached_tokens    = std::clamp(static_cast<int>(outcome.metrics.reused_prompt_tokens),
                                            0, input_tokens);
    const int reasoning_tokens = std::clamp(outcome.reasoning_tokens, 0, output_tokens);
    return Json{
        {"input_tokens", input_tokens},
        {"input_tokens_details", Json{{"cached_tokens", cached_tokens}}},
        {"output_tokens", output_tokens},
        {"output_tokens_details", Json{{"reasoning_tokens", reasoning_tokens}}},
        {"total_tokens", input_tokens + output_tokens},
        {"thinking_control_applied", outcome.thinking.applied},
    };
}

Json make_response_envelope(const OpenAIResponsesIdentity& identity, const char* status,
                            Json output_items, Json usage, Json incomplete_details) {
    return Json{
        {"id", identity.id},
        {"object", "response"},
        {"created_at", identity.created_at},
        {"status", status},
        {"error", nullptr},
        {"incomplete_details", std::move(incomplete_details)},
        {"model", identity.model},
        {"output", std::move(output_items)},
        {"usage", std::move(usage)},
    };
}

Json make_reasoning_item(const std::string& id, const std::string& text, const char* status) {
    Json content = Json::array();
    if (!text.empty() || std::string_view(status) == "completed") {
        content.push_back(Json{{"type", "reasoning_text"}, {"text", text}});
    }
    return Json{
        {"id", id},
        {"type", "reasoning"},
        {"status", status},
        {"summary", Json::array()},
        {"content", std::move(content)},
    };
}

Json make_message_item(const std::string& id, const std::string& text, const char* status) {
    Json content = Json::array();
    if (std::string_view(status) == "completed") {
        content.push_back(
            Json{{"type", "output_text"}, {"text", text}, {"annotations", Json::array()}});
    }
    return Json{
        {"id", id},
        {"type", "message"},
        {"role", "assistant"},
        {"status", status},
        {"content", std::move(content)},
    };
}

Json make_function_call_item(const std::string& id, const std::string& call_id,
                             const std::string& name, const std::string& arguments,
                             const char* status) {
    return Json{
        {"id", id},
        {"type", "function_call"},
        {"call_id", call_id},
        {"name", name},
        {"arguments", arguments},
        {"status", status},
    };
}

} // namespace

OpenAIResponsesIdentity make_openai_responses_identity(std::string model) {
    return OpenAIResponsesIdentity{
        .id         = new_openai_response_id(),
        .model      = std::move(model),
        .created_at = unix_time_now(),
    };
}

std::string make_responses_response(const OpenAIResponsesIdentity& identity,
                                    const GenerationOutcome& outcome) {
    Json output_items = Json::array();
    if (!outcome.reasoning.empty()) {
        output_items.push_back(
            make_reasoning_item(new_openai_response_reasoning_id(), outcome.reasoning, "completed"));
    }
    if (!outcome.text.empty() || (outcome.tool_calls.empty() && outcome.reasoning.empty())) {
        output_items.push_back(
            make_message_item(new_openai_response_message_id(), outcome.text, "completed"));
    }
    for (const qwengine::GeneratedToolCall& tc : outcome.tool_calls) {
        output_items.push_back(make_function_call_item(
            new_openai_response_function_call_id(), new_openai_chat_tool_call_id(), tc.name,
            tc.arguments_json.empty() ? std::string("{}") : tc.arguments_json, "completed"));
    }

    const bool incomplete   = is_incomplete_outcome(outcome);
    const char* status      = incomplete ? "incomplete" : "completed";
    Json incomplete_details = incomplete ? Json{{"reason", "max_output_tokens"}} : Json(nullptr);

    Json env = make_response_envelope(identity, status, std::move(output_items),
                                      responses_usage_json(outcome), std::move(incomplete_details));
    if (outcome.snapshot_id && !outcome.snapshot_id->empty()) {
        env["snapshot_id"] = *outcome.snapshot_id;
    }
    return env.dump();
}

OpenAIResponsesStream::OpenAIResponsesStream(OpenAIResponsesIdentity identity)
    : identity_(std::move(identity)) {}

std::string OpenAIResponsesStream::emit(const char* event_name, nlohmann::json payload) {
    payload["type"]            = event_name;
    payload["sequence_number"] = sequence_number_++;
    return std::string("event: ") + event_name + "\ndata: " + payload.dump() + "\n\n";
}

std::vector<std::string> OpenAIResponsesStream::start() {
    if (started_ || finished_) {
        throw std::logic_error("OpenAI Responses stream already started");
    }
    started_ = true;
    Json in_progress =
        make_response_envelope(identity_, "in_progress", Json::array(), nullptr, nullptr);
    std::vector<std::string> events;
    events.reserve(2);
    events.push_back(emit("response.created", Json{{"response", in_progress}}));
    events.push_back(emit("response.in_progress", Json{{"response", std::move(in_progress)}}));
    return events;
}

void OpenAIResponsesStream::ensure_reasoning_open(std::vector<std::string>& out) {
    if (reasoning_open_ || reasoning_closed_) { return; }
    reasoning_item_id_      = new_openai_response_reasoning_id();
    reasoning_output_index_ = next_output_index_++;
    reasoning_open_         = true;
    out.push_back(emit(
        "response.output_item.added",
        Json{{"output_index", reasoning_output_index_},
             {"item", make_reasoning_item(reasoning_item_id_, "", "in_progress")}}));
}

void OpenAIResponsesStream::close_reasoning_if_open(std::vector<std::string>& out,
                                                    const std::string& final_text) {
    if (!reasoning_open_ || reasoning_closed_) { return; }
    if (final_text.size() > reasoning_accumulated_.size() &&
        final_text.starts_with(reasoning_accumulated_)) {
        const std::string suffix = final_text.substr(reasoning_accumulated_.size());
        reasoning_accumulated_   = final_text;
        out.push_back(emit("response.reasoning_text.delta",
                           Json{{"item_id", reasoning_item_id_},
                                {"output_index", reasoning_output_index_},
                                {"content_index", 0},
                                {"delta", suffix}}));
    }
    const std::string& resolved =
        final_text.empty() ? reasoning_accumulated_ : final_text;
    reasoning_accumulated_ = resolved;
    out.push_back(emit("response.reasoning_text.done",
                       Json{{"item_id", reasoning_item_id_},
                            {"output_index", reasoning_output_index_},
                            {"content_index", 0},
                            {"text", resolved}}));
    out.push_back(emit(
        "response.output_item.done",
        Json{{"output_index", reasoning_output_index_},
             {"item", make_reasoning_item(reasoning_item_id_, resolved, "completed")}}));
    reasoning_open_   = false;
    reasoning_closed_ = true;
}

void OpenAIResponsesStream::ensure_message_open(std::vector<std::string>& out) {
    close_reasoning_if_open(out, reasoning_accumulated_);
    if (message_open_ || message_closed_) { return; }
    message_item_id_      = new_openai_response_message_id();
    message_output_index_ = next_output_index_++;
    message_open_         = true;
    out.push_back(emit(
        "response.output_item.added",
        Json{{"output_index", message_output_index_},
             {"item", make_message_item(message_item_id_, "", "in_progress")}}));
    out.push_back(emit(
        "response.content_part.added",
        Json{{"item_id", message_item_id_},
             {"output_index", message_output_index_},
             {"content_index", 0},
             {"part", Json{{"type", "output_text"},
                           {"text", ""},
                           {"annotations", Json::array()}}}}));
}

void OpenAIResponsesStream::close_message_if_open(std::vector<std::string>& out,
                                                  const std::string& final_text) {
    if (!message_open_ || message_closed_) { return; }
    if (final_text.size() > message_accumulated_.size() &&
        final_text.starts_with(message_accumulated_)) {
        const std::string suffix = final_text.substr(message_accumulated_.size());
        message_accumulated_     = final_text;
        out.push_back(emit("response.output_text.delta",
                           Json{{"item_id", message_item_id_},
                                {"output_index", message_output_index_},
                                {"content_index", 0},
                                {"delta", suffix}}));
    }
    const std::string& resolved = final_text.empty() ? message_accumulated_ : final_text;
    message_accumulated_        = resolved;
    out.push_back(emit("response.output_text.done",
                       Json{{"item_id", message_item_id_},
                            {"output_index", message_output_index_},
                            {"content_index", 0},
                            {"text", resolved}}));
    out.push_back(emit(
        "response.content_part.done",
        Json{{"item_id", message_item_id_},
             {"output_index", message_output_index_},
             {"content_index", 0},
             {"part", Json{{"type", "output_text"},
                           {"text", resolved},
                           {"annotations", Json::array()}}}}));
    out.push_back(emit(
        "response.output_item.done",
        Json{{"output_index", message_output_index_},
             {"item", make_message_item(message_item_id_, resolved, "completed")}}));
    message_open_   = false;
    message_closed_ = true;
}

std::vector<std::string> OpenAIResponsesStream::reasoning_delta(const std::string& text) {
    std::vector<std::string> out;
    if (text.empty() || finished_ || reasoning_closed_) { return out; }
    ensure_reasoning_open(out);
    reasoning_accumulated_ += text;
    out.push_back(emit("response.reasoning_text.delta",
                       Json{{"item_id", reasoning_item_id_},
                            {"output_index", reasoning_output_index_},
                            {"content_index", 0},
                            {"delta", text}}));
    return out;
}

std::vector<std::string> OpenAIResponsesStream::content_delta(const std::string& text) {
    std::vector<std::string> out;
    if (text.empty() || finished_ || message_closed_) { return out; }
    ensure_message_open(out);
    message_accumulated_ += text;
    out.push_back(emit("response.output_text.delta",
                       Json{{"item_id", message_item_id_},
                            {"output_index", message_output_index_},
                            {"content_index", 0},
                            {"delta", text}}));
    return out;
}

std::vector<std::string> OpenAIResponsesStream::finish(const GenerationOutcome& outcome) {
    if (!started_ || finished_) {
        throw std::logic_error("invalid OpenAI Responses stream finish state");
    }
    finished_ = true;

    std::vector<std::string> out;

    // Close or materialize reasoning item.
    if (reasoning_open_) {
        close_reasoning_if_open(out, outcome.reasoning);
    } else if (!reasoning_closed_ && !outcome.reasoning.empty()) {
        ensure_reasoning_open(out);
        reasoning_accumulated_ = outcome.reasoning;
        out.push_back(emit("response.reasoning_text.delta",
                           Json{{"item_id", reasoning_item_id_},
                                {"output_index", reasoning_output_index_},
                                {"content_index", 0},
                                {"delta", outcome.reasoning}}));
        close_reasoning_if_open(out, outcome.reasoning);
    }

    // Close or materialize assistant text item (including fallback text flushed at end).
    if (message_open_) {
        close_message_if_open(out, outcome.text);
    } else if (!message_closed_ && !outcome.text.empty()) {
        ensure_message_open(out);
        message_accumulated_ = outcome.text;
        out.push_back(emit("response.output_text.delta",
                           Json{{"item_id", message_item_id_},
                                {"output_index", message_output_index_},
                                {"content_index", 0},
                                {"delta", outcome.text}}));
        close_message_if_open(out, outcome.text);
    }

    Json final_output_items = Json::array();
    if (reasoning_closed_) {
        final_output_items.push_back(
            make_reasoning_item(reasoning_item_id_, reasoning_accumulated_, "completed"));
    }
    if (message_closed_) {
        final_output_items.push_back(
            make_message_item(message_item_id_, message_accumulated_, "completed"));
    }

    // Emit structured tool calls.
    for (const qwengine::GeneratedToolCall& tc : outcome.tool_calls) {
        const std::string fc_id   = new_openai_response_function_call_id();
        const std::string call_id = new_openai_chat_tool_call_id();
        const std::string args    = tc.arguments_json.empty() ? std::string("{}") : tc.arguments_json;
        const int idx             = next_output_index_++;

        out.push_back(emit(
            "response.output_item.added",
            Json{{"output_index", idx},
                 {"item", make_function_call_item(fc_id, call_id, tc.name, "", "in_progress")}}));
        out.push_back(emit("response.function_call_arguments.delta",
                           Json{{"item_id", fc_id}, {"output_index", idx}, {"delta", args}}));
        out.push_back(emit("response.function_call_arguments.done",
                           Json{{"item_id", fc_id}, {"output_index", idx}, {"arguments", args}}));
        Json done_item = make_function_call_item(fc_id, call_id, tc.name, args, "completed");
        out.push_back(
            emit("response.output_item.done", Json{{"output_index", idx}, {"item", done_item}}));
        final_output_items.push_back(std::move(done_item));
    }

    const bool incomplete   = is_incomplete_outcome(outcome);
    const char* status      = incomplete ? "incomplete" : "completed";
    const char* final_event = incomplete ? "response.incomplete" : "response.completed";
    Json incomplete_details = incomplete ? Json{{"reason", "max_output_tokens"}} : Json(nullptr);

    Json final_response =
        make_response_envelope(identity_, status, std::move(final_output_items),
                               responses_usage_json(outcome), std::move(incomplete_details));
    if (outcome.snapshot_id && !outcome.snapshot_id->empty()) {
        final_response["snapshot_id"] = *outcome.snapshot_id;
    }
    out.push_back(emit(final_event, Json{{"response", std::move(final_response)}}));
    return out;
}

} // namespace qwengine::serve
