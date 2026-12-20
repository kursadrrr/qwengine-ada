// Native OpenAI Responses API (/v1/responses) request parser for qwengine-ada.
#include "serve/openai_responses.h"

#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwengine::serve {
namespace {

using Json = RequestJson;

constexpr std::size_t kResponsesMaxToolNameLen = 128;

std::string to_lower_ascii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        if (ch >= 'A' && ch <= 'Z') { ch = static_cast<char>(ch - 'A' + 'a'); }
    }
    return out;
}

std::optional<std::string> optional_string(const Json& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_string()) { bad_request(std::string(key) + " must be a string", key); }
    return object.at(key).get<std::string>();
}

std::optional<bool> optional_tri_bool(const Json& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_boolean()) { bad_request(std::string(key) + " must be a boolean", key); }
    return object.at(key).get<bool>();
}

std::optional<std::uint64_t> optional_seed(const Json& object) {
    if (!object.contains("seed") || object.at("seed").is_null()) { return std::nullopt; }
    const Json& value = object.at("seed");
    if (!value.is_number_integer()) { bad_request("seed must be an integer", "seed"); }
    if (value.is_number_unsigned()) { return value.get<std::uint64_t>(); }
    return static_cast<std::uint64_t>(value.get<std::int64_t>());
}

std::optional<qwengine::ReasoningEffort> normalize_qwen4_effort(std::string_view raw) {
    const std::string lower = to_lower_ascii(raw);
    if (lower == "off" || lower == "none") {
        return qwengine::ReasoningEffort::None;
    }
    if (lower == "minimal" || lower == "low") { return qwengine::ReasoningEffort::Low; }
    if (lower == "medium" || lower == "high") { return qwengine::ReasoningEffort::High; }
    if (lower == "xhigh" || lower == "max" || lower == "ultra") {
        return qwengine::ReasoningEffort::XHigh;
    }
    return std::nullopt;
}

std::string extract_text_from_value(const Json& value) {
    if (value.is_null()) { return {}; }
    if (value.is_string()) { return value.get<std::string>(); }
    if (value.is_array()) {
        std::string combined;
        for (const Json& part : value) {
            if (part.is_string()) {
                combined += part.get<std::string>();
                continue;
            }
            if (!part.is_object()) {
                combined += part.dump();
                continue;
            }
            const std::string ptype =
                (part.contains("type") && part.at("type").is_string())
                    ? to_lower_ascii(part.at("type").get<std::string>())
                    : std::string();
            if (ptype == "text" || ptype == "input_text" || ptype == "output_text" ||
                ptype == "reasoning_text" || ptype == "summary_text") {
                if (part.contains("text") && part.at("text").is_string()) {
                    combined += part.at("text").get<std::string>();
                }
            } else if (ptype == "refusal") {
                if (part.contains("refusal") && part.at("refusal").is_string()) {
                    combined += part.at("refusal").get<std::string>();
                }
            } else if (part.contains("text") && part.at("text").is_string()) {
                combined += part.at("text").get<std::string>();
            }
        }
        return combined;
    }
    return value.dump();
}

void append_content_parts_from_value(const Json& value, std::vector<ContentPart>& out,
                                     bool allow_media, const char* default_text_type) {
    if (value.is_null()) { return; }
    if (value.is_string()) {
        out.push_back(ContentPart{.text = value.get<std::string>(), .type_raw = default_text_type});
        return;
    }
    if (!value.is_array()) {
        out.push_back(ContentPart{.text = value.dump(), .type_raw = default_text_type});
        return;
    }
    for (const Json& part : value) {
        if (part.is_string()) {
            out.push_back(
                ContentPart{.text = part.get<std::string>(), .type_raw = default_text_type});
            continue;
        }
        if (!part.is_object()) {
            out.push_back(ContentPart{.text = part.dump(), .type_raw = default_text_type});
            continue;
        }
        const std::string ptype =
            (part.contains("type") && part.at("type").is_string())
                ? to_lower_ascii(part.at("type").get<std::string>())
                : std::string();
        if (ptype == "text" || ptype == "input_text" || ptype == "output_text" ||
            ptype == "reasoning_text" || ptype == "summary_text") {
            if (part.contains("text") && part.at("text").is_string()) {
                out.push_back(
                    ContentPart{.text = part.at("text").get<std::string>(), .type_raw = ptype});
            }
        } else if (ptype == "refusal") {
            if (part.contains("refusal") && part.at("refusal").is_string()) {
                out.push_back(
                    ContentPart{.text = part.at("refusal").get<std::string>(), .type_raw = ptype});
            }
        } else if (allow_media &&
                   (ptype == "input_image" || ptype == "image_url" || ptype == "image")) {
            std::string url;
            if (part.contains("image_url")) {
                const Json& iu = part.at("image_url");
                if (iu.is_string()) {
                    url = iu.get<std::string>();
                } else if (iu.is_object() && iu.contains("url") && iu.at("url").is_string()) {
                    url = iu.at("url").get<std::string>();
                }
            } else if (part.contains("url") && part.at("url").is_string()) {
                url = part.at("url").get<std::string>();
            } else if (part.contains("image") && part.at("image").is_string()) {
                url = part.at("image").get<std::string>();
            }
            if (!url.empty()) {
                ContentPart cp;
                cp.kind      = ContentPartKind::ImageUrl;
                cp.media_url = std::move(url);
                cp.type_raw  = ptype;
                out.push_back(std::move(cp));
            }
        } else if (allow_media &&
                   (ptype == "input_video" || ptype == "video_url" || ptype == "video")) {
            ContentPart cp;
            cp.type_raw = ptype;
            if (part.contains("fps") && part.at("fps").is_number()) {
                cp.video_fps = part.at("fps").get<double>();
            }
            if (part.contains("frames") && part.at("frames").is_array()) {
                cp.kind = ContentPartKind::VideoFrames;
                for (const Json& f : part.at("frames")) {
                    if (f.is_string()) cp.frame_urls.push_back(f.get<std::string>());
                }
                if (!cp.frame_urls.empty()) out.push_back(std::move(cp));
            } else if (part.contains("video") && part.at("video").is_array()) {
                cp.kind = ContentPartKind::VideoFrames;
                for (const Json& f : part.at("video")) {
                    if (f.is_string()) cp.frame_urls.push_back(f.get<std::string>());
                }
                if (!cp.frame_urls.empty()) out.push_back(std::move(cp));
            } else {
                std::string url;
                if (part.contains("video_url")) {
                    const Json& vu = part.at("video_url");
                    if (vu.is_string()) {
                        url = vu.get<std::string>();
                    } else if (vu.is_object() && vu.contains("url") && vu.at("url").is_string()) {
                        url = vu.at("url").get<std::string>();
                        if (!cp.video_fps && vu.contains("fps") && vu.at("fps").is_number()) {
                            cp.video_fps = vu.at("fps").get<double>();
                        }
                    }
                } else if (part.contains("url") && part.at("url").is_string()) {
                    url = part.at("url").get<std::string>();
                } else if (part.contains("video") && part.at("video").is_string()) {
                    url = part.at("video").get<std::string>();
                }
                if (!url.empty()) {
                    cp.kind      = ContentPartKind::VideoUrl;
                    cp.media_url = std::move(url);
                    out.push_back(std::move(cp));
                }
            }
        } else if (allow_media && (ptype == "input_file" || ptype == "file")) {
            const Json& fobj =
                (part.contains("file") && part.at("file").is_object()) ? part.at("file") : part;
            std::string url;
            if (fobj.contains("file_data") && fobj.at("file_data").is_string()) {
                url = fobj.at("file_data").get<std::string>();
            } else if (fobj.contains("file_url") && fobj.at("file_url").is_string()) {
                url = fobj.at("file_url").get<std::string>();
            } else if (fobj.contains("url") && fobj.at("url").is_string()) {
                url = fobj.at("url").get<std::string>();
            }
            const std::string fname =
                (fobj.contains("filename") && fobj.at("filename").is_string())
                    ? to_lower_ascii(fobj.at("filename").get<std::string>())
                    : std::string();
            const std::string lu =
                to_lower_ascii(url.substr(0, std::min<std::size_t>(url.size(), 64)));
            const bool is_video =
                lu.starts_with("data:video/") || fname.ends_with(".mp4") ||
                fname.ends_with(".mov") || fname.ends_with(".webm") || fname.ends_with(".mkv") ||
                fname.ends_with(".avi") || fname.ends_with(".m4v");
            const bool is_image =
                lu.starts_with("data:image/") || fname.ends_with(".png") ||
                fname.ends_with(".jpg") || fname.ends_with(".jpeg") || fname.ends_with(".webp") ||
                fname.ends_with(".gif") || fname.ends_with(".bmp");
            if (!url.empty() && is_video) {
                ContentPart cp;
                cp.kind      = ContentPartKind::VideoUrl;
                cp.media_url = std::move(url);
                cp.type_raw  = ptype;
                out.push_back(std::move(cp));
            } else if (!url.empty() && is_image) {
                ContentPart cp;
                cp.kind      = ContentPartKind::ImageUrl;
                cp.media_url = std::move(url);
                cp.type_raw  = ptype;
                out.push_back(std::move(cp));
            } else {
                out.push_back(ContentPart{
                    .text     = "[Non-visual attachment omitted: attach images/videos or text]",
                    .type_raw = ptype});
            }
        } else if (ptype == "input_audio" || ptype == "input_file") {
            out.push_back(ContentPart{
                .text     = "[Non-visual attachment omitted: attach images/videos or text]",
                .type_raw = ptype});
        } else if (part.contains("text") && part.at("text").is_string()) {
            out.push_back(
                ContentPart{.text = part.at("text").get<std::string>(), .type_raw = ptype});
        }
    }
}

std::string normalize_tool_arguments_json(const Json& raw_args) {
    if (raw_args.is_null()) { return "{}"; }
    if (raw_args.is_object()) { return raw_args.dump(); }
    if (raw_args.is_string()) {
        const std::string text = raw_args.get<std::string>();
        const auto first       = text.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) { return "{}"; }
        try {
            Json parsed = Json::parse(text);
            if (parsed.is_object()) { return parsed.dump(); }
            return Json{{"value", std::move(parsed)}}.dump();
        } catch (const std::exception&) { return Json{{"input", text}}.dump(); }
    }
    return Json{{"value", raw_args}}.dump();
}

void parse_responses_tools(const Json& body, GenerationRequest& output) {
    output.tool_name_max_length = kResponsesMaxToolNameLen;
    if (!body.contains("tools") || body.at("tools").is_null()) { return; }
    const Json& tools = body.at("tools");
    if (!tools.is_array()) { bad_request("tools must be an array", "tools"); }

    output.tools.reserve(tools.size());
    for (const Json& item : tools) {
        if (!item.is_object()) { continue; }
        const std::string type =
            (item.contains("type") && item.at("type").is_string())
                ? item.at("type").get<std::string>()
                : std::string("function");
        if (type != "function") {
            // Hosted/non-function tool specs (e.g. web_search, tool_search) are ignored gracefully.
            continue;
        }
        const Json& fn_obj =
            (item.contains("function") && item.at("function").is_object()) ? item.at("function")
                                                                          : item;
        if (!fn_obj.contains("name") || !fn_obj.at("name").is_string()) {
            bad_request("function tool must contain a string name", "tools");
        }
        std::string name = fn_obj.at("name").get<std::string>();
        if (!valid_tool_name(name, kResponsesMaxToolNameLen)) {
            bad_request("function name must match [A-Za-z0-9_-]{1,128}", "tools");
        }

        ToolDefinition def;
        def.name = std::move(name);
        if (fn_obj.contains("description") && fn_obj.at("description").is_string()) {
            def.description = fn_obj.at("description").get<std::string>();
        }
        if (!fn_obj.contains("parameters") || fn_obj.at("parameters").is_null()) {
            def.input_schema_json = Json{{"type", "object"}, {"properties", Json::object()}}.dump();
        } else if (fn_obj.at("parameters").is_object()) {
            def.input_schema_json = fn_obj.at("parameters").dump();
        } else {
            bad_request("function parameters must be a JSON object", "tools");
        }
        output.tools.push_back(std::move(def));
    }
}

void parse_responses_tool_choice(const Json& body, GenerationRequest& output) {
    if (!body.contains("tool_choice") || body.at("tool_choice").is_null()) { return; }
    const Json& choice = body.at("tool_choice");
    if (choice.is_string()) {
        const std::string mode = to_lower_ascii(choice.get<std::string>());
        if (mode == "none") {
            output.tool_choice.mode = ToolChoiceMode::None;
        } else {
            output.tool_choice.mode = ToolChoiceMode::Auto;
        }
        return;
    }
    if (!choice.is_object()) { return; }
    const std::string type =
        (choice.contains("type") && choice.at("type").is_string())
            ? to_lower_ascii(choice.at("type").get<std::string>())
            : std::string();
    if (type == "none") {
        output.tool_choice.mode = ToolChoiceMode::None;
    } else if (type == "allowed_tools") {
        const Json& cfg =
            (choice.contains("allowed_tools") && choice.at("allowed_tools").is_object())
                ? choice.at("allowed_tools")
                : choice;
        if (cfg.contains("tools") && cfg.at("tools").is_array()) {
            std::vector<std::string> allowed;
            for (const Json& entry : cfg.at("tools")) {
                if (entry.is_object() && entry.contains("name") && entry.at("name").is_string()) {
                    allowed.push_back(entry.at("name").get<std::string>());
                }
            }
            if (!allowed.empty()) {
                std::erase_if(output.tools, [&](const ToolDefinition& tool) {
                    return std::find(allowed.begin(), allowed.end(), tool.name) == allowed.end();
                });
            }
        }
        output.tool_choice.mode = ToolChoiceMode::Auto;
    } else {
        output.tool_choice.mode = ToolChoiceMode::Auto;
    }
}

void parse_responses_input(const Json& body, GenerationRequest& output) {
    if (const auto instructions = optional_string(body, "instructions")) {
        if (!instructions->empty()) {
            ChatTurn sys_turn;
            sys_turn.role = ChatRole::System;
            sys_turn.content.push_back(ContentPart{.text = *instructions, .type_raw = "text"});
            output.messages.push_back(std::move(sys_turn));
        }
    }

    if (!body.contains("input") || body.at("input").is_null()) {
        if (output.messages.empty()) {
            ChatTurn empty_user;
            empty_user.role = ChatRole::User;
            empty_user.content.push_back(ContentPart{.text = "", .type_raw = "text"});
            output.messages.push_back(std::move(empty_user));
        }
        return;
    }

    const Json& input = body.at("input");
    if (input.is_string()) {
        ChatTurn user_turn;
        user_turn.role = ChatRole::User;
        user_turn.content.push_back(
            ContentPart{.text = input.get<std::string>(), .type_raw = "input_text"});
        output.messages.push_back(std::move(user_turn));
        return;
    }
    if (!input.is_array()) {
        bad_request("input must be a string or an array of items", "input");
    }

    std::optional<ChatTurn> pending_assistant;
    auto flush_assistant = [&]() {
        if (!pending_assistant) { return; }
        output.messages.push_back(std::move(*pending_assistant));
        pending_assistant.reset();
    };
    auto ensure_assistant = [&]() -> ChatTurn& {
        if (!pending_assistant) {
            ChatTurn turn;
            turn.role         = ChatRole::Assistant;
            pending_assistant = std::move(turn);
        }
        return *pending_assistant;
    };

    for (const Json& item : input) {
        if (item.is_string()) {
            flush_assistant();
            ChatTurn turn;
            turn.role = ChatRole::User;
            turn.content.push_back(
                ContentPart{.text = item.get<std::string>(), .type_raw = "input_text"});
            output.messages.push_back(std::move(turn));
            continue;
        }
        if (!item.is_object()) { continue; }

        const std::string item_type =
            (item.contains("type") && item.at("type").is_string())
                ? to_lower_ascii(item.at("type").get<std::string>())
                : std::string();
        const std::string item_role =
            (item.contains("role") && item.at("role").is_string())
                ? to_lower_ascii(item.at("role").get<std::string>())
                : std::string();

        if (item_type == "reasoning") {
            std::string rtext;
            if (item.contains("content") && !item.at("content").is_null()) {
                rtext = extract_text_from_value(item.at("content"));
            }
            if (rtext.empty() && item.contains("summary") && !item.at("summary").is_null()) {
                rtext = extract_text_from_value(item.at("summary"));
            }
            if (pending_assistant && !pending_assistant->tool_calls.empty()) { flush_assistant(); }
            if (!rtext.empty()) {
                ChatTurn& asst = ensure_assistant();
                if (!asst.reasoning_content.empty()) { asst.reasoning_content += "\n\n"; }
                asst.reasoning_content += rtext;
            }
            continue;
        }

        if (item_type == "function_call" || item_type == "custom_tool_call") {
            std::string name =
                (item.contains("name") && item.at("name").is_string())
                    ? item.at("name").get<std::string>()
                    : std::string();
            if (name.empty()) { name = "unknown_tool"; }
            std::string call_id;
            if (item.contains("call_id") && item.at("call_id").is_string() &&
                !item.at("call_id").get<std::string>().empty()) {
                call_id = item.at("call_id").get<std::string>();
            } else if (item.contains("id") && item.at("id").is_string() &&
                       !item.at("id").get<std::string>().empty()) {
                call_id = item.at("id").get<std::string>();
            } else {
                call_id = new_openai_chat_tool_call_id();
            }

            std::string args_json = "{}";
            if (item_type == "custom_tool_call") {
                const char* key = (name == "exec") ? "code" : "input";
                const std::string raw_in =
                    item.contains("input") ? extract_text_from_value(item.at("input"))
                                           : std::string();
                args_json = Json{{key, raw_in}}.dump();
            } else if (item.contains("arguments")) {
                args_json = normalize_tool_arguments_json(item.at("arguments"));
            }

            ChatTurn& asst = ensure_assistant();
            asst.tool_calls.push_back(ToolCall{
                .id             = std::move(call_id),
                .name           = std::move(name),
                .arguments_json = std::move(args_json),
            });
            continue;
        }

        if (item_type == "function_call_output" || item_type == "custom_tool_call_output") {
            flush_assistant();
            ChatTurn tool_turn;
            tool_turn.role = ChatRole::Tool;
            if (item.contains("call_id") && item.at("call_id").is_string()) {
                tool_turn.tool_call_id = item.at("call_id").get<std::string>();
            } else if (item.contains("id") && item.at("id").is_string()) {
                tool_turn.tool_call_id = item.at("id").get<std::string>();
            }
            if (item.contains("output")) {
                append_content_parts_from_value(item.at("output"), tool_turn.content,
                                                /*allow_media=*/true, "text");
            }
            if (tool_turn.content.empty()) {
                tool_turn.content.push_back(ContentPart{.text = "", .type_raw = "text"});
            }
            output.messages.push_back(std::move(tool_turn));
            continue;
        }

        if (item_type == "message" || !item_role.empty()) {
            if (item_role == "assistant") {
                const std::string text =
                    item.contains("content") ? extract_text_from_value(item.at("content"))
                                             : std::string();
                if (pending_assistant && !pending_assistant->tool_calls.empty()) {
                    flush_assistant();
                }
                ChatTurn& asst = ensure_assistant();
                if (!text.empty()) {
                    asst.content.push_back(ContentPart{.text = text, .type_raw = "output_text"});
                }
                if (item.contains("tool_calls") && item.at("tool_calls").is_array()) {
                    for (const Json& tc : item.at("tool_calls")) {
                        if (!tc.is_object()) { continue; }
                        const Json& fn =
                            (tc.contains("function") && tc.at("function").is_object())
                                ? tc.at("function")
                                : tc;
                        std::string name =
                            (fn.contains("name") && fn.at("name").is_string())
                                ? fn.at("name").get<std::string>()
                                : std::string("unknown_tool");
                        std::string cid =
                            (tc.contains("id") && tc.at("id").is_string())
                                ? tc.at("id").get<std::string>()
                                : new_openai_chat_tool_call_id();
                        std::string args = fn.contains("arguments")
                                               ? normalize_tool_arguments_json(fn.at("arguments"))
                                               : std::string("{}");
                        asst.tool_calls.push_back(ToolCall{std::move(cid), std::move(name),
                                                           std::move(args)});
                    }
                }
                continue;
            }

            flush_assistant();
            ChatTurn turn;
            bool allow_media = true;
            if (item_role == "system") {
                turn.role   = ChatRole::System;
                allow_media = false;
            } else if (item_role == "developer") {
                turn.role   = ChatRole::Developer;
                allow_media = false;
            } else if (item_role == "tool") {
                turn.role = ChatRole::Tool;
                if (item.contains("tool_call_id") && item.at("tool_call_id").is_string()) {
                    turn.tool_call_id = item.at("tool_call_id").get<std::string>();
                }
            } else {
                turn.role = ChatRole::User;
            }
            if (item.contains("content")) {
                append_content_parts_from_value(item.at("content"), turn.content, allow_media,
                                                "input_text");
            }
            if (turn.content.empty()) {
                turn.content.push_back(ContentPart{.text = "", .type_raw = "input_text"});
            }
            output.messages.push_back(std::move(turn));
            continue;
        }

        // Ignore unsupported non-conversational item types (compaction, item_reference, etc.).
    }

    flush_assistant();

    if (output.messages.empty()) {
        ChatTurn empty_user;
        empty_user.role = ChatRole::User;
        empty_user.content.push_back(ContentPart{.text = "", .type_raw = "text"});
        output.messages.push_back(std::move(empty_user));
    }
}

void parse_responses_sampling(const Json& body, GenerationRequest& output) {
    const Json* extra = nullptr;
    if (body.contains("extra_params") && !body.at("extra_params").is_null()) {
        if (!body.at("extra_params").is_object()) {
            bad_request("extra_params must be an object", "extra_params");
        }
        extra = &body.at("extra_params");
    }
    auto check_repetition_penalty = [](const Json& obj) {
        if (obj.contains("repetition_penalty") && !obj.at("repetition_penalty").is_null()) {
            if (!obj.at("repetition_penalty").is_number()) {
                bad_request("repetition_penalty must be a number", "repetition_penalty");
            }
            const double value = obj.at("repetition_penalty").get<double>();
            if (!std::isfinite(value) || value != 1.0) {
                bad_request(
                    "a non-neutral repetition_penalty requires a sampler transform that qwengine does "
                    "not provide; only repetition_penalty=1 is accepted",
                    "repetition_penalty", "repetition_penalty_not_supported");
            }
        }
    };
    check_repetition_penalty(body);
    if (extra != nullptr) { check_repetition_penalty(*extra); }

    auto num = [&](const char* key) -> std::optional<double> {
        if (auto v = optional_number(body, key)) { return v; }
        if (extra != nullptr) { return optional_number(*extra, key); }
        return std::nullopt;
    };
    auto integer = [&](const char* key) -> std::optional<int> {
        if (auto v = optional_int(body, key)) { return v; }
        if (extra != nullptr) { return optional_int(*extra, key); }
        return std::nullopt;
    };

    SamplingParams& s   = output.sampling;
    s.temperature       = num("temperature");
    s.top_p             = num("top_p");
    s.min_p             = num("min_p");
    s.top_k             = integer("top_k");
    if (s.top_k && *s.top_k > 20) { s.top_k = 20; }
    s.presence_penalty  = num("presence_penalty");
    s.frequency_penalty = num("frequency_penalty");
    s.seed              = optional_seed(body);
    if (!s.seed && extra != nullptr) { s.seed = optional_seed(*extra); }
}

void parse_responses_stop(const Json& body, GenerationRequest& output) {
    if (!body.contains("stop") || body.at("stop").is_null()) { return; }
    output.stop_strings_apply_to_reasoning = false;
    if (body.contains("stop_strings_apply_to_reasoning") &&
        !body.at("stop_strings_apply_to_reasoning").is_null()) {
        if (!body.at("stop_strings_apply_to_reasoning").is_boolean()) {
            bad_request("stop_strings_apply_to_reasoning must be a boolean",
                        "stop_strings_apply_to_reasoning");
        }
        output.stop_strings_apply_to_reasoning =
            body.at("stop_strings_apply_to_reasoning").get<bool>();
    }
    const Json& stop                       = body.at("stop");
    auto append                            = [&](const Json& value) {
        if (!value.is_string()) { bad_request("stop entries must be strings", "stop"); }
        std::string text = value.get<std::string>();
        if (!text.empty()) { output.stop_strings.push_back(std::move(text)); }
    };
    if (stop.is_string()) {
        append(stop);
    } else if (stop.is_array()) {
        for (const Json& value : stop) {
            append(value);
            if (output.stop_strings.size() >= 4) { break; }
        }
    }
}

void parse_responses_reasoning_and_template(const Json& body, GenerationRequest& output) {
    std::optional<qwengine::ReasoningEffort> effort;
    std::optional<int> budget_opt = optional_int(body, "thinking_budget");
    if (body.contains("reasoning") && body.at("reasoning").is_object()) {
        const Json& r = body.at("reasoning");
        if (r.contains("effort") && r.at("effort").is_string()) {
            effort = normalize_qwen4_effort(r.at("effort").get<std::string>());
        }
        if (!budget_opt) { budget_opt = optional_int(r, "budget_tokens"); }
        if (!budget_opt) { budget_opt = optional_int(r, "thinking_budget"); }
    }
    if (!budget_opt && body.contains("extra_params") && body.at("extra_params").is_object()) {
        budget_opt = optional_int(body.at("extra_params"), "thinking_budget");
    }
    if (!effort) {
        if (const auto raw = optional_string(body, "reasoning_effort")) {
            effort = normalize_qwen4_effort(*raw);
        }
    }

    std::optional<bool> enable_thinking   = optional_tri_bool(body, "enable_thinking");
    std::optional<bool> preserve_thinking = optional_tri_bool(body, "preserve_thinking");
    std::optional<bool> disable_thinking_control =
        optional_tri_bool(body, "disable_thinking_control");
    if (!disable_thinking_control && body.contains("extra_params") &&
        body.at("extra_params").is_object()) {
        disable_thinking_control =
            optional_tri_bool(body.at("extra_params"), "disable_thinking_control");
    }

    Json clean_kwargs = Json::object();
    if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
        clean_kwargs = body.at("chat_template_kwargs");
        if (!effort && clean_kwargs.contains("reasoning_effort") &&
            clean_kwargs.at("reasoning_effort").is_string()) {
            effort = normalize_qwen4_effort(clean_kwargs.at("reasoning_effort").get<std::string>());
        }
        if (!enable_thinking && clean_kwargs.contains("enable_thinking") &&
            clean_kwargs.at("enable_thinking").is_boolean()) {
            enable_thinking = clean_kwargs.at("enable_thinking").get<bool>();
        }
        if (!preserve_thinking && clean_kwargs.contains("preserve_thinking") &&
            clean_kwargs.at("preserve_thinking").is_boolean()) {
            preserve_thinking = clean_kwargs.at("preserve_thinking").get<bool>();
        }
        if (!disable_thinking_control && clean_kwargs.contains("disable_thinking_control") &&
            clean_kwargs.at("disable_thinking_control").is_boolean()) {
            disable_thinking_control = clean_kwargs.at("disable_thinking_control").get<bool>();
        }
        if (!budget_opt) { budget_opt = optional_int(clean_kwargs, "thinking_budget"); }
        clean_kwargs.erase("reasoning_effort");
        clean_kwargs.erase("enable_thinking");
        clean_kwargs.erase("preserve_thinking");
        clean_kwargs.erase("disable_thinking_control");
        clean_kwargs.erase("thinking_budget");
    }

    if (budget_opt) {
        if (*budget_opt <= 0) {
            bad_request("thinking_budget must be positive", "thinking_budget");
        }
        output.thinking_budget = static_cast<std::uint32_t>(*budget_opt);
    }

    if (effort) {
        output.reasoning_effort = *effort;
        output.enable_thinking  = (*effort != qwengine::ReasoningEffort::None);
    } else if (enable_thinking) {
        output.enable_thinking = *enable_thinking;
    }
    if (preserve_thinking) { output.preserve_thinking = *preserve_thinking; }
    output.disable_thinking_control = disable_thinking_control.value_or(false);
    if (!clean_kwargs.empty()) { output.chat_template_kwargs_json = clean_kwargs.dump(); }
}

void parse_qwengine_extensions(const Json& body, GenerationRequest& output) {
    // Optional MoE routing overrides: "moe_topk": 8..16, "moe_entropy_topk": "8,12,1.6" or
    // {"base": 8, "boost": 12, "threshold": 1.6}.
    MoeRoutingConfig cfg;
    bool has_moe = false;
    if (const std::optional<int> tk = optional_int(body, "moe_topk")) {
        if (*tk < 8 || *tk > 16) {
            bad_request("moe_topk must be in [8, 16]", "moe_topk");
        }
        cfg.top_k = *tk;
        has_moe   = true;
    }
    if (body.contains("moe_entropy_topk") && !body.at("moe_entropy_topk").is_null()) {
        const Json& ent = body.at("moe_entropy_topk");
        int base = 8, boost = 8;
        double thresh = -1.0;
        if (ent.is_string()) {
            const std::string s = ent.get<std::string>();
            float tf            = -1.0F;
            char extra          = '\0';
            if (std::sscanf(s.c_str(), "%d,%d,%f%c", &base, &boost, &tf, &extra) != 3) {
                bad_request("moe_entropy_topk string must have format BASE,BOOST,THRESH",
                            "moe_entropy_topk");
            }
            thresh = static_cast<double>(tf);
        } else if (ent.is_object()) {
            const auto b = optional_int(ent, "base");
            const auto k = optional_int(ent, "boost");
            const auto t = optional_number(ent, "threshold");
            if (!b || !k || !t) {
                bad_request("moe_entropy_topk object requires base, boost, threshold",
                            "moe_entropy_topk");
            }
            base   = *b;
            boost  = *k;
            thresh = *t;
        } else {
            bad_request("moe_entropy_topk must be a 'BASE,BOOST,THRESH' string or object",
                        "moe_entropy_topk");
        }
        if (base < 1 || base > 16 || boost < base || boost > 16 || !std::isfinite(thresh) ||
            thresh < 0.0) {
            bad_request(
                "invalid moe_entropy_topk values (expected 1<=base<=boost<=16, threshold>=0)",
                "moe_entropy_topk");
        }
        cfg.entropy_base_k    = base;
        cfg.entropy_boost_k   = boost;
        cfg.entropy_threshold = static_cast<float>(thresh);
        has_moe               = true;
    }
    if (has_moe) { output.moe_routing = cfg; }

    // Optional named state forking controls for TTC / GRPO prefix branching.
    if (body.contains("parent_snapshot") && !body.at("parent_snapshot").is_null()) {
        if (!body.at("parent_snapshot").is_string() ||
            body.at("parent_snapshot").get<std::string>().empty()) {
            bad_request("parent_snapshot must be a non-empty string", "parent_snapshot");
        }
        output.parent_snapshot = body.at("parent_snapshot").get<std::string>();
    }
    if (body.contains("snapshot_tag") && !body.at("snapshot_tag").is_null()) {
        if (!body.at("snapshot_tag").is_string() ||
            body.at("snapshot_tag").get<std::string>().empty()) {
            bad_request("snapshot_tag must be a non-empty string", "snapshot_tag");
        }
        output.snapshot_tag = body.at("snapshot_tag").get<std::string>();
    }
    output.fork_from_prefix = optional_bool(body, "fork_from_prefix", false);
}

} // namespace

OpenAIResponsesRequest parse_responses_request(const RequestJson& body,
                                               const RequestLimits& limits) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }

    OpenAIResponsesRequest output;
    if (!body.contains("model") || !body.at("model").is_string() ||
        body.at("model").get<std::string>().empty()) {
        bad_request("missing required field: model", "model");
    }
    output.model  = body.at("model").get<std::string>();
    output.stream = optional_bool(body, "stream", false);

    parse_responses_tools(body, output.generation);
    parse_responses_tool_choice(body, output.generation);
    parse_responses_input(body, output.generation);
    parse_responses_sampling(body, output.generation);
    parse_responses_stop(body, output.generation);
    parse_responses_reasoning_and_template(body, output.generation);
    parse_qwengine_extensions(body, output.generation);

    std::optional<int> limit = optional_int(body, "max_output_tokens");
    if (!limit) { limit = optional_int(body, "max_completion_tokens"); }
    if (!limit) { limit = optional_int(body, "max_tokens"); }
    if (limit) {
        if (*limit < 0) { bad_request("max_output_tokens must be nonnegative", "max_output_tokens"); }
        output.generation.max_tokens = *limit;
    } else {
        output.generation.max_tokens = limits.default_max_tokens;
    }

    return output;
}

} // namespace qwengine::serve
