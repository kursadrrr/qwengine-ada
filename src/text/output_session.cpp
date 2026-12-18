// Modified for qwengine from cinference:src/models/qwen3_5/frontend/output_session.cpp @ 383e5db. See NOTICE.
#include "text/output_session.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"
#include "text/unicode.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwengine::text {
namespace {
constexpr std::string_view kThinkClose           = "</think>";
constexpr std::string_view kToolCallOpen         = "<tool_call>";
constexpr std::string_view kToolCallClose        = "</tool_call>";
constexpr std::string_view kImplicitToolCallNl   = "<tool_call>\n<function=";
constexpr std::string_view kImplicitToolCallFlat = "<tool_call><function=";
constexpr std::string_view kUtf8Replacement      = "\xef\xbf\xbd";

// In Qwen4, </think>, <tool_call>, and </tool_call> are marked special=true in
// tokenizer_config.json. Keep them visible to the reasoning/tool-call state machines even when
// ordinary special tokens are suppressed — including <tool_call> inside reasoning so a forgotten
// </think> before a real tool call still transitions cleanly into Content/tool parsing.
bool preserve_structural_special(std::string_view bytes, bool in_reasoning,
                                 bool parse_tools) noexcept {
    if (in_reasoning && bytes == kThinkClose) return true;
    if (parse_tools && (bytes == kToolCallOpen || bytes == kToolCallClose)) {
        return true;
    }
    return false;
}

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

void append_delta(PublishedOutput& output, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!output.empty() && output.back().channel == channel) {
        output.back().text += text;
    } else {
        output.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

std::string consume_generated_utf8(std::string& pending) {
    std::string decoded;
    decoded.reserve(pending.size());
    std::size_t offset = 0;
    while (offset < pending.size()) {
        const auto lead    = static_cast<unsigned char>(pending[offset]);
        std::size_t length = 0;
        if (lead <= 0x7fU) {
            decoded.push_back(pending[offset]);
            ++offset;
            continue;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length = 2;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length = 3;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length = 4;
        } else {
            decoded.append(kUtf8Replacement);
            ++offset;
            continue;
        }

        bool malformed = false;
        for (std::size_t index = 1; index < length; ++index) {
            if (offset + index >= pending.size()) {
                pending.erase(0, offset);
                return decoded;
            }
            const auto byte      = static_cast<unsigned char>(pending[offset + index]);
            unsigned int minimum = 0x80U;
            unsigned int maximum = 0xbfU;
            if (index == 1) {
                if (lead == 0xe0U) {
                    minimum = 0xa0U;
                } else if (lead == 0xedU) {
                    maximum = 0x9fU;
                } else if (lead == 0xf0U) {
                    minimum = 0x90U;
                } else if (lead == 0xf4U) {
                    maximum = 0x8fU;
                }
            }
            if (byte < minimum || byte > maximum) {
                // Replace one maximal subpart. The first byte that cannot continue this sequence
                // is deliberately left for the next iteration, so valid following text is kept.
                decoded.append(kUtf8Replacement);
                offset += index;
                malformed = true;
                break;
            }
        }
        if (malformed) { continue; }

        decoded.append(pending, offset, length);
        offset += length;
    }
    pending.clear();
    return decoded;
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker,
                                  bool allow_complete = false) {
    const std::size_t maximum = std::min(text.size(), marker.size());
    for (std::size_t size = maximum; size != 0; --size) {
        if (!allow_complete && size == marker.size()) { continue; }
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

struct DecoderState {
    std::string utf8_pending;
    std::string think_marker_pending;
    std::array<std::string, 2> stop_pending;
    bool in_reasoning              = false;
    bool strip_content_leading     = false;
    bool terminal                  = false;
    std::uint64_t decoded_bytes    = 0;
    std::uint32_t reasoning_tokens = 0;
    std::optional<std::uint32_t> matched_stop_order;
};

struct SemanticThinkingState {
    std::optional<std::uint32_t> budget;
    std::string close_pending;
    std::string recent_text;
    std::vector<TokenId> recent_tokens;
    std::uint32_t initial_output_budget         = 0;
    std::uint32_t model_thinking_tokens         = 0;
    std::uint32_t last_loop_check_tokens        = 0;
    std::uint32_t last_stagnation_check_tokens  = 0;
    std::uint32_t consecutive_stagnant_blocks   = 0;
    std::uint32_t stagnation_trigger_tokens     = 0;
    std::uint32_t injected_tokens               = 0;
    bool in_reasoning                           = false;
    bool stagnation_detected                    = false;
    bool control_pending                        = false;
    bool applied                                = false;
};

bool detect_hesitation_spiral(std::string_view tail_text) noexcept {
    if (tail_text.size() < 256U) { return false; }
    std::string lower;
    lower.reserve(tail_text.size());
    for (unsigned char c : tail_text) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    static constexpr std::array<std::string_view, 15> kStallPhrases = {
        "let me write",
        "writing the response",
        "final response",
        "no more tool calls",
        "ok. writing",
        "ready to write",
        "ready to respond",
        "now let me write",
        "i'll write the",
        "let's write the",
        "cevabı yazayım",
        "yanıtı yazayım",
        "şimdi yazayım",
        "son yanıtı yaz",
        "araç çağrısı yok",
    };
    std::size_t hits = 0;
    for (std::string_view phrase : kStallPhrases) {
        std::size_t pos = 0;
        while ((pos = lower.find(phrase, pos)) != std::string::npos) {
            ++hits;
            pos += phrase.size();
            if (hits >= 5U) { return true; }
        }
    }
    return false;
}

bool detect_thinking_loop(const SemanticThinkingState& state) noexcept {
    if (state.model_thinking_tokens >= 1024U && detect_hesitation_spiral(state.recent_text)) {
        return true;
    }
    const std::vector<TokenId>& recent = state.recent_tokens;
    constexpr std::size_t kWin = 384;
    if (recent.size() < kWin) { return false; }
    const TokenId* w = recent.data() + (recent.size() - kWin);

    // 1. Exact periodic cycle at tail: same p-token block repeated >=5x covering >=48 tokens.
    for (std::size_t p = 1; p <= 76; ++p) {
        const std::size_t span = std::max<std::size_t>(5U * p, 48U);
        if (span > kWin) { continue; }
        bool match = true;
        for (std::size_t i = kWin - span; i + p < kWin; ++i) {
            if (w[i] != w[i + p]) {
                match = false;
                break;
            }
        }
        if (match) { return true; }
    }

    // 2. Degenerate low-vocabulary / jittered emit-loop detection over the 384-token tail.
    // Only arm heuristic loop checks after 1536 thinking tokens so hex/ARM64/Smali dumps never
    // false-fire (exact periodic cycles above and hesitation spirals remain active earlier).
    if (state.model_thinking_tokens < 1536U) { return false; }

    std::array<TokenId, kWin> sorted_ids{};
    std::copy_n(w, kWin, sorted_ids.begin());
    std::sort(sorted_ids.begin(), sorted_ids.end());
    std::size_t unique_cnt = 1;
    for (std::size_t i = 1; i < kWin; ++i) {
        if (sorted_ids[i] != sorted_ids[i - 1]) { ++unique_cnt; }
    }
    if (unique_cnt <= 10U) { return true; }

    constexpr std::size_t kNgramLen = 12U;
    constexpr std::size_t kNgrams12 = kWin - (kNgramLen - 1U);
    std::array<std::uint64_t, kNgrams12> hashes{};
    auto mix64 = [](std::uint64_t x) noexcept -> std::uint64_t {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    for (std::size_t i = 0; i < kNgrams12; ++i) {
        std::uint64_t h = mix64(static_cast<std::uint32_t>(w[i]));
        for (std::size_t j = 1; j < kNgramLen; ++j) {
            h = mix64(h ^ static_cast<std::uint32_t>(w[i + j]));
        }
        hashes[i] = h;
    }
    std::sort(hashes.begin(), hashes.end());
    std::size_t dup_12grams = 0;
    for (std::size_t i = 1; i < kNgrams12; ++i) {
        if (hashes[i] == hashes[i - 1]) { ++dup_12grams; }
    }
    return dup_12grams >= 220U; // >= 59% exact duplicate 12-grams in last 384 thinking tokens
}

// 256-token 2-gram novelty semantic stagnation detector (Agent 4 §2C):
// Over consecutive 256-token reasoning windows (t >= 2048), compare unique 2-grams against the
// preceding 3 windows (768 tokens). If novelty < 0.20 for 2 consecutive 256-token blocks, mark
// stagnation to pull forward clean sentence-boundary thinking closure.
void update_semantic_stagnation(SemanticThinkingState& state) noexcept {
    constexpr std::size_t kBlockTokens = 256U;
    constexpr std::size_t kPrevTokens  = 768U; // 3 previous windows
    constexpr std::size_t kTotalTokens = kPrevTokens + kBlockTokens;
    constexpr std::size_t kPrevBigrams = kPrevTokens - 1U;
    constexpr std::size_t kCurBigrams  = kBlockTokens - 1U;
    constexpr float kNoveltyThreshold  = 0.20F;

    if (state.model_thinking_tokens < 2048U || state.recent_tokens.size() < kTotalTokens) {
        return;
    }
    state.last_stagnation_check_tokens = state.model_thinking_tokens;

    const TokenId* base = state.recent_tokens.data() + (state.recent_tokens.size() - kTotalTokens);
    auto pack_bigram    = [](TokenId a, TokenId b) noexcept -> std::uint64_t {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32U) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
    };

    std::array<std::uint64_t, kPrevBigrams> prev_bigrams{};
    for (std::size_t i = 0; i < kPrevBigrams; ++i) {
        prev_bigrams[i] = pack_bigram(base[i], base[i + 1U]);
    }
    std::sort(prev_bigrams.begin(), prev_bigrams.end());
    const auto prev_end = std::unique(prev_bigrams.begin(), prev_bigrams.end());

    const TokenId* cur = base + kPrevTokens;
    std::array<std::uint64_t, kCurBigrams> cur_bigrams{};
    for (std::size_t i = 0; i < kCurBigrams; ++i) {
        cur_bigrams[i] = pack_bigram(cur[i], cur[i + 1U]);
    }
    std::sort(cur_bigrams.begin(), cur_bigrams.end());
    const auto cur_end = std::unique(cur_bigrams.begin(), cur_bigrams.end());

    std::size_t novel_bigrams = 0;
    for (auto it = cur_bigrams.begin(); it != cur_end; ++it) {
        if (!std::binary_search(prev_bigrams.begin(), prev_end, *it)) { ++novel_bigrams; }
    }

    const float novelty_ratio =
        static_cast<float>(novel_bigrams) / static_cast<float>(kCurBigrams);
    if (novelty_ratio < kNoveltyThreshold) {
        ++state.consecutive_stagnant_blocks;
        if (state.consecutive_stagnant_blocks >= 2U && !state.stagnation_detected) {
            state.stagnation_detected       = true;
            state.stagnation_trigger_tokens = state.model_thinking_tokens;
        }
    } else {
        state.consecutive_stagnant_blocks = 0U;
    }
}

bool ends_at_sentence_or_paragraph_boundary(std::string_view text) noexcept {
    if (text.size() < 2U || text.back() != '\n') { return false; }
    std::size_t pos = text.size() - 1U;
    while (pos > 0U && (text[pos - 1U] == '\r' || text[pos - 1U] == ' ' || text[pos - 1U] == '\t')) {
        --pos;
    }
    if (pos == 0U) { return false; }
    const char prev = text[pos - 1U];
    return prev == '\n' || prev == '.' || prev == '!' || prev == '?';
}

void feed_semantic_thinking(SemanticThinkingState& state, std::string_view bytes,
                            bool close_on_tool_call = false,
                            bool token_is_special_tool_call = false,
                            bool token_is_special_think_close = false) {
    if (!state.in_reasoning || bytes.empty()) { return; }
    state.recent_text.append(bytes);
    if (state.recent_text.size() > 2048U) {
        state.recent_text.erase(0, state.recent_text.size() - 2048U);
    }
    state.close_pending.append(bytes);
    const bool hit_think_close = token_is_special_think_close;
    const bool hit_implicit_tool =
        close_on_tool_call &&
        (token_is_special_tool_call ||
         state.close_pending.find(kImplicitToolCallNl) != std::string::npos ||
         state.close_pending.find(kImplicitToolCallFlat) != std::string::npos);
    if (hit_think_close || hit_implicit_tool) {
        state.close_pending.clear();
        state.recent_text.clear();
        state.recent_tokens.clear();
        state.in_reasoning                = false;
        state.stagnation_detected         = false;
        state.stagnation_trigger_tokens   = 0U;
        state.consecutive_stagnant_blocks = 0U;
        state.last_stagnation_check_tokens = 0U;
        state.control_pending             = false;
        return;
    }
    std::size_t hold = 0U;
    if (close_on_tool_call) {
        hold = std::max(hold, longest_suffix_prefix(state.close_pending, kImplicitToolCallNl, true));
        hold = std::max(hold, longest_suffix_prefix(state.close_pending, kImplicitToolCallFlat, true));
    }
    state.close_pending.erase(0, state.close_pending.size() - hold);
}

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

std::size_t stop_hold_size(std::string_view text, OutputChannel channel, const StopPolicy& policy) {
    std::size_t hold = 0;
    for (const StopString& stop : policy.strings) {
        if (stop.channel != channel) { continue; }
        hold = std::max(hold, longest_suffix_prefix(text, stop.text));
    }
    return hold;
}

void feed_channel(DecoderState& state, OutputChannel channel, std::string_view text,
                  const StopPolicy& policy, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match) {
    if (text.empty()) { return; }
    std::string combined          = state.stop_pending[channel_index(channel)];
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;

    if (best_match != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const std::uint64_t byte_cut = combined_start + found;
            const auto order             = static_cast<std::uint32_t>(declaration);
            if (!stop_match_precedes(committed_tokens, byte_cut, order, *best_match)) { continue; }

            PublishedOutput candidate = emitted;
            append_delta(candidate, channel, combined.substr(0, found));
            if (stop.include_in_output) { append_delta(candidate, channel, stop.text); }
            *best_match = StopMatch{.found             = true,
                                    .committed_tokens  = committed_tokens,
                                    .byte_cut          = byte_cut,
                                    .declaration_order = order,
                                    .output            = std::move(candidate)};
        }
    }

    const std::size_t hold = stop_hold_size(combined, channel, policy);
    append_delta(emitted, channel, combined.substr(0, combined.size() - hold));
    state.stop_pending[channel_index(channel)] = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
}

void close_channel(DecoderState& state, OutputChannel channel, PublishedOutput& emitted) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    append_delta(emitted, channel, std::move(pending));
    pending.clear();
}

void feed_content(DecoderState& state, std::string text, const StopPolicy& policy,
                  PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best_match) {
    if (state.strip_content_leading) {
        std::size_t begin = 0;
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
            ++begin;
        }
        text.erase(0, begin);
        if (!text.empty()) { state.strip_content_leading = false; }
    }
    feed_channel(state, OutputChannel::Content, text, policy, emitted, committed_tokens,
                 best_match);
}

void feed_decoded_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                       PublishedOutput& emitted, std::uint32_t committed_tokens,
                       StopMatch* best_match, bool parse_tools = false,
                       bool token_is_special_tool_call = false,
                       bool token_is_special_think_close = false) {
    if (!state.in_reasoning) {
        feed_content(state, std::string(text), policy, emitted, committed_tokens, best_match);
        return;
    }

    state.think_marker_pending.append(text);
    if (token_is_special_think_close) {
        const std::size_t marker = state.think_marker_pending.rfind(kThinkClose);
        if (marker != std::string::npos) {
            feed_channel(state, OutputChannel::Reasoning,
                         std::string_view(state.think_marker_pending).substr(0, marker), policy,
                         emitted, committed_tokens, best_match);
            close_channel(state, OutputChannel::Reasoning, emitted);
            std::string content = state.think_marker_pending.substr(marker + kThinkClose.size());
            state.think_marker_pending.clear();
            state.in_reasoning          = false;
            state.strip_content_leading = true;
            feed_content(state, std::move(content), policy, emitted, committed_tokens, best_match);
            return;
        }
    }

    // Long-context recovery: if the model forgets </think> and directly emits a tool call
    // (either via Qwen4's dedicated special <tool_call> token or literal <tool_call>\n<function=),
    // implicitly close Reasoning right before <tool_call> and route it to Content/tool parsing
    // instead of returning output=0, tool_calls=0.
    if (parse_tools) {
        std::size_t tc_pos = std::string::npos;
        if (token_is_special_tool_call) {
            tc_pos = state.think_marker_pending.find(kToolCallOpen);
        }
        if (tc_pos == std::string::npos) {
            tc_pos = state.think_marker_pending.find(kImplicitToolCallNl);
        }
        if (tc_pos == std::string::npos) {
            tc_pos = state.think_marker_pending.find(kImplicitToolCallFlat);
        }
        if (tc_pos != std::string::npos) {
            feed_channel(state, OutputChannel::Reasoning,
                         std::string_view(state.think_marker_pending).substr(0, tc_pos), policy,
                         emitted, committed_tokens, best_match);
            close_channel(state, OutputChannel::Reasoning, emitted);
            std::string content = state.think_marker_pending.substr(tc_pos);
            state.think_marker_pending.clear();
            state.in_reasoning          = false;
            state.strip_content_leading = false;
            feed_content(state, std::move(content), policy, emitted, committed_tokens, best_match);
            return;
        }
    }

    std::size_t hold = 0U;
    if (parse_tools) {
        hold = std::max(hold, longest_suffix_prefix(state.think_marker_pending, kImplicitToolCallNl, true));
        hold = std::max(hold, longest_suffix_prefix(state.think_marker_pending, kImplicitToolCallFlat, true));
    }
    const std::size_t safe = state.think_marker_pending.size() - hold;
    feed_channel(state, OutputChannel::Reasoning,
                 std::string_view(state.think_marker_pending).substr(0, safe), policy, emitted,
                 committed_tokens, best_match);
    state.think_marker_pending.erase(0, safe);
}

void feed_token_bytes(DecoderState& state, std::string_view bytes, const StopPolicy& policy,
                      PublishedOutput& emitted, std::uint32_t committed_tokens,
                      StopMatch* best_match, bool parse_tools = false,
                      bool token_is_special_tool_call = false,
                      bool token_is_special_think_close = false) {
    state.utf8_pending.append(bytes);
    const std::string text = consume_generated_utf8(state.utf8_pending);
    feed_decoded_text(state, text, policy, emitted, committed_tokens, best_match, parse_tools,
                      token_is_special_tool_call, token_is_special_think_close);
}

void terminalize(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                 std::uint32_t committed_tokens) {
    if (!state.utf8_pending.empty()) {
        // A token budget can end between byte-level tokens of one code point.
        // Publish the standard replacement character rather than an invalid
        // UTF-8 suffix; the logical token prefix remains exact.
        state.utf8_pending.clear();
        feed_decoded_text(state, kUtf8Replacement, policy, emitted, committed_tokens, nullptr);
    }
    if (state.in_reasoning) {
        feed_channel(state, OutputChannel::Reasoning, state.think_marker_pending, policy, emitted,
                     committed_tokens, nullptr);
        state.think_marker_pending.clear();
        close_channel(state, OutputChannel::Reasoning, emitted);
    } else {
        close_channel(state, OutputChannel::Content, emitted);
    }
    state.stop_pending = {};
    state.terminal     = true;
}

DecoderState terminal_state(DecoderState state) {
    state.utf8_pending.clear();
    state.think_marker_pending.clear();
    state.stop_pending = {};
    state.terminal     = true;
    return state;
}

} // namespace

class OutputSession::Impl {
public:
    Impl(std::shared_ptr<const Tokenizer> tokenizer_, StopPolicy policy_, OutputOptions output,
         bool starts_in_reasoning, ThinkingControlOptions thinking,
         std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens_,
         std::shared_ptr<const ToolCallOutputContract> tool_call_output_)
        : tokenizer(std::move(tokenizer_)), policy(std::move(policy_)),
          thinking_control_tokens(std::move(thinking_control_tokens_)),
          preserve_special(output.raw || output.preserve_special_tokens),
          split_reasoning(starts_in_reasoning && !output.raw),
          parse_tools(!output.raw && tool_call_output_ != nullptr),
          disable_thinking_control(thinking.disable_thinking_control),
          tool_call_output(output.raw ? nullptr : std::move(tool_call_output_),
                           output.tool_name_max_length) {
        if (!disable_thinking_control && thinking.budget && *thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        state.in_reasoning = split_reasoning;
        if (!disable_thinking_control) { semantic.budget = thinking.budget; }
        // Always track thinking semantically when reasoning starts so loop-guard and
        // premature-EOS recovery remain active even when no explicit thinking_budget is set.
        semantic.in_reasoning = starts_in_reasoning;
    }

    std::shared_ptr<const Tokenizer> tokenizer;
    StopPolicy policy;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool preserve_special         = false;
    bool split_reasoning          = false;
    bool parse_tools              = false;
    bool disable_thinking_control = false;
    DecoderState state;
    DecoderState preview_state;
    SemanticThinkingState semantic;
    SemanticThinkingState preview_semantic;
    PublishedOutput preview_output;
    ToolCallOutputDecoder tool_call_output;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    bool preview_ready = false;
};

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::move(other.values_)), size_(std::exchange(other.size_, 0)) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) {
        values_ = std::move(other.values_);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void PublishedOutput::clear() noexcept {
    for (std::size_t index = 0; index < size_; ++index) { values_[index] = {}; }
    size_ = 0;
}

void PublishedOutput::push_back(OutputDelta value) {
    if (size_ == values_.size()) {
        throw std::logic_error("output decoder produced more than two channel transitions");
    }
    values_[size_++] = std::move(value);
}

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(
    std::shared_ptr<const Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
    bool starts_in_reasoning, ThinkingControlOptions thinking,
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
    std::shared_ptr<const ToolCallOutputContract> tool_call_output)
    : impl_(std::make_unique<Impl>(
          std::move(tokenizer), std::move(policy), output, starts_in_reasoning, thinking,
          std::move(thinking_control_tokens), std::move(tool_call_output))) {}

OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (impl_->semantic.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    impl_->preview_state            = impl_->state;
    impl_->preview_semantic         = impl_->semantic;
    if (impl_->preview_semantic.initial_output_budget == 0U) {
        impl_->preview_semantic.initial_output_budget = total_budget_remaining;
    }
    impl_->preview_output.clear();

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              ContinuationAction continuation = ContinuationAction::Decode) {
        if (reason != FinishReason::None) { impl_->preview_semantic.control_pending = false; }
        impl_->preview_ready = true;
        return OutputDecision{
            .accepted_tokens = count,
            .finish_reason   = reason,
            .continuation    = continuation,
        };
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::uint32_t count      = static_cast<std::uint32_t>(index + 1);
        const TokenId token            = tokens[index];
        const DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);
        const bool is_special_tool_call =
            impl_->parse_tools && decoded.special && decoded.bytes == kToolCallOpen;
        const bool is_special_think_close = decoded.special && decoded.bytes == kThinkClose;

        const bool stop_token =
            std::find(impl_->policy.token_ids.begin(), impl_->policy.token_ids.end(), token) !=
            impl_->policy.token_ids.end();
        const bool premature_eos_in_think =
            !impl_->disable_thinking_control &&
            stop_token && impl_->preview_state.in_reasoning &&
            impl_->preview_semantic.in_reasoning && !impl_->preview_semantic.applied &&
            impl_->thinking_control_tokens != nullptr &&
            (total_budget_remaining - static_cast<std::uint32_t>(index)) >=
                impl_->thinking_control_tokens->size() + 1U;
        if (premature_eos_in_think) {
            // Model prematurely emitted <|im_end|> while still inside <think> with zero visible
            // output. Intercept the bogus stop token and inject the canonical </think> close so
            // the model immediately emits its real answer / tool call instead of a blank reply.
            impl_->preview_semantic.control_pending = true;
            return complete(static_cast<std::uint32_t>(index), FinishReason::None,
                            ContinuationAction::ApplyTargetControl);
        }

        if (impl_->preview_state.in_reasoning) { ++impl_->preview_state.reasoning_tokens; }
        if (impl_->preview_semantic.in_reasoning) {
            ++impl_->preview_semantic.model_thinking_tokens;
            if (!impl_->disable_thinking_control) {
                if (impl_->preview_semantic.budget &&
                    impl_->preview_semantic.model_thinking_tokens >
                        *impl_->preview_semantic.budget) {
                    throw std::logic_error("model output exceeded the licensed thinking budget");
                }
                impl_->preview_semantic.recent_tokens.push_back(token);
                if (impl_->preview_semantic.recent_tokens.size() > 1280U) {
                    impl_->preview_semantic.recent_tokens.erase(
                        impl_->preview_semantic.recent_tokens.begin(),
                        impl_->preview_semantic.recent_tokens.begin() + 256);
                }
            }
            feed_semantic_thinking(impl_->preview_semantic, decoded.bytes, impl_->parse_tools,
                                   is_special_tool_call, is_special_think_close);
        }

        DecoderState before_state;
        PublishedOutput before_output;
        if (stop_token && !impl_->policy.publish_stop_token) {
            before_state  = impl_->preview_state;
            before_output = impl_->preview_output;
        }

        StopMatch match;
        const bool keep_bytes =
            impl_->preserve_special || !decoded.special ||
            preserve_structural_special(decoded.bytes, impl_->preview_state.in_reasoning,
                                        impl_->parse_tools);
        const std::string_view bytes = keep_bytes ? decoded.bytes : std::string_view{};
        feed_token_bytes(impl_->preview_state, bytes, impl_->policy, impl_->preview_output, count,
                         &match, impl_->parse_tools, is_special_tool_call, is_special_think_close);

        if (match.found) {
            impl_->preview_state = terminal_state(std::move(impl_->preview_state));
            impl_->preview_state.matched_stop_order = match.declaration_order;
            impl_->preview_output                   = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }

        if (stop_token) {
            if (!impl_->policy.publish_stop_token) {
                impl_->preview_state  = std::move(before_state);
                impl_->preview_output = std::move(before_output);
            }
            terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
            return complete(count, FinishReason::StopToken);
        }
    }

    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, count);
        return complete(count, limit_reason);
    }
    const std::uint32_t after_round = total_budget_remaining - count;
    const bool can_inject_control =
        !impl_->disable_thinking_control &&
        impl_->thinking_control_tokens != nullptr &&
        after_round >= impl_->thinking_control_tokens->size() + 1U;
    bool loop_detected = false;
    if (impl_->preview_semantic.in_reasoning && can_inject_control &&
        impl_->preview_semantic.model_thinking_tokens >= 512U &&
        impl_->preview_semantic.model_thinking_tokens -
                impl_->preview_semantic.last_loop_check_tokens >=
            64U) {
        impl_->preview_semantic.last_loop_check_tokens =
            impl_->preview_semantic.model_thinking_tokens;
        loop_detected = detect_thinking_loop(impl_->preview_semantic);
    }
    if (impl_->preview_semantic.in_reasoning && can_inject_control &&
        impl_->preview_semantic.model_thinking_tokens >= 2048U &&
        impl_->preview_semantic.model_thinking_tokens -
                impl_->preview_semantic.last_stagnation_check_tokens >=
            256U) {
        update_semantic_stagnation(impl_->preview_semantic);
    }
    bool soft_landing_close = false;
    if (impl_->preview_semantic.in_reasoning && can_inject_control) {
        const bool at_boundary =
            ends_at_sentence_or_paragraph_boundary(impl_->preview_semantic.recent_text);
        if (impl_->preview_semantic.stagnation_detected) {
            const bool stagnation_hard_fallback =
                impl_->preview_semantic.model_thinking_tokens >=
                impl_->preview_semantic.stagnation_trigger_tokens + 64U;
            if (at_boundary || stagnation_hard_fallback) { soft_landing_close = true; }
        }
        if (!soft_landing_close) {
            const std::uint32_t t_cur = impl_->preview_semantic.model_thinking_tokens;
            if (impl_->preview_semantic.budget) {
                const std::uint32_t b = *impl_->preview_semantic.budget;
                if (b >= 512U) {
                    const std::uint32_t t_soft_boundary =
                        static_cast<std::uint32_t>((static_cast<std::uint64_t>(b) * 90ULL) / 100ULL);
                    if (t_cur >= t_soft_boundary && at_boundary) { soft_landing_close = true; }
                }
            } else if (impl_->preview_semantic.initial_output_budget >= 2048U) {
                const std::uint32_t t_max = impl_->preview_semantic.initial_output_budget;
                const std::uint32_t t_soft_boundary =
                    static_cast<std::uint32_t>((static_cast<std::uint64_t>(t_max) * 72ULL) / 100ULL);
                const std::uint32_t t_hard =
                    static_cast<std::uint32_t>((static_cast<std::uint64_t>(t_max) * 80ULL) / 100ULL);
                if (t_cur >= t_hard || (t_cur >= t_soft_boundary && at_boundary)) {
                    soft_landing_close = true;
                }
            }
        }
    }
    if (!impl_->disable_thinking_control && impl_->preview_semantic.in_reasoning &&
        ((impl_->preview_semantic.budget &&
          impl_->preview_semantic.model_thinking_tokens == *impl_->preview_semantic.budget) ||
         loop_detected || soft_landing_close)) {
        impl_->preview_semantic.control_pending = true;
        return complete(count, FinishReason::None, ContinuationAction::ApplyTargetControl);
    }
    return complete(count, FinishReason::None);
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr || !impl_->semantic.budget || !impl_->semantic.in_reasoning ||
        impl_->semantic.applied) {
        return total_budget_remaining;
    }
    if (impl_->semantic.control_pending ||
        impl_->semantic.model_thinking_tokens >= *impl_->semantic.budget) {
        return 0;
    }
    return std::min(total_budget_remaining,
                    *impl_->semantic.budget - impl_->semantic.model_thinking_tokens);
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->semantic.control_pending || !impl_->thinking_control_tokens) {
        return {};
    }
    return *impl_->thinking_control_tokens;
}

OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || tokens.size() != expected.size() ||
        !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }

    impl_->preview_state            = impl_->state;
    impl_->preview_semantic         = impl_->semantic;
    impl_->preview_output.clear();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const TokenId token                = tokens[index];
        const DecodedTokenView decoded     = impl_->tokenizer->decoded_token(token);
        const bool is_special_think_close  = decoded.special && decoded.bytes == kThinkClose;
        if (impl_->preview_state.in_reasoning) { ++impl_->preview_state.reasoning_tokens; }
        feed_semantic_thinking(impl_->preview_semantic, decoded.bytes, false, false,
                               is_special_think_close);
        const bool keep_bytes =
            impl_->preserve_special || !decoded.special ||
            preserve_structural_special(decoded.bytes, impl_->preview_state.in_reasoning,
                                        impl_->parse_tools);
        const std::string_view presentation_bytes =
            keep_bytes ? decoded.bytes : std::string_view{};
        feed_token_bytes(impl_->preview_state, presentation_bytes, impl_->policy,
                         impl_->preview_output, static_cast<std::uint32_t>(index + 1), nullptr,
                         false, false, is_special_think_close);
    }
    if (impl_->preview_semantic.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the thinking phase");
    }
    if (impl_->split_reasoning && impl_->preview_state.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the reasoning channel");
    }
    impl_->preview_semantic.control_pending = false;
    impl_->preview_semantic.applied         = true;
    impl_->preview_semantic.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    impl_->preview_ready                    = true;
    return OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (!impl_->semantic.budget || !impl_->semantic.in_reasoning ||
        effective_output_tokens <= *impl_->semantic.budget) {
        return;
    }
    const std::uint64_t remaining =
        static_cast<std::uint64_t>(effective_output_tokens) - *impl_->semantic.budget;
    const std::uint64_t required =
        static_cast<std::uint64_t>(impl_->thinking_control_tokens->size()) + 1U;
    if (remaining < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control "
            "suffix and one post-close model token");
    }
}

OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->preview_state            = impl_->state;
    impl_->preview_semantic         = impl_->semantic;
    impl_->preview_semantic.control_pending = false;
    impl_->preview_output.clear();
    terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, 0);
    impl_->preview_ready = true;
    return OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (impl_ == nullptr || !impl_->preview_ready) { std::terminate(); }
    using std::swap;
    swap(impl_->state, impl_->preview_state);
    swap(impl_->semantic, impl_->preview_semantic);
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    impl_->preview_ready = false;

    for (OutputDelta& delta : output) {
        if (delta.channel == OutputChannel::Content) {
            delta.text = impl_->tool_call_output.feed(delta.text);
        }
    }
    if (impl_->state.terminal) {
        ToolCallOutputDecoder::Terminal terminal = impl_->tool_call_output.finish();
        impl_->tool_calls                            = std::move(terminal.tool_calls);
        impl_->tool_call_parse                       = terminal.diagnostics;
        if (!terminal.content.empty()) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : output) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content != nullptr) {
                content->text += terminal.content;
            } else {
                output.push_back(OutputDelta{.channel = OutputChannel::Content,
                                             .text    = std::move(terminal.content)});
            }
        }
    }
    return output;
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->tool_calls) : std::vector<GeneratedToolCall>{};
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->tool_call_parse : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return ThinkingBudgetStats{
        .configured_budget     = impl_->semantic.budget,
        .model_thinking_tokens = impl_->semantic.model_thinking_tokens,
        .injected_tokens       = impl_->semantic.injected_tokens,
        .applied               = impl_->semantic.applied,
    };
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->state.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *impl_->state.matched_stop_order;
    if (index >= impl_->policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return impl_->policy.strings[index].text;
}

float OutputSession::compute_think_soft_landing_bias(std::size_t thinking_tokens,
                                                     std::size_t max_tokens,
                                                     std::size_t thinking_budget) noexcept {
    if (thinking_budget != 0U || max_tokens < 2048U) { return 0.0F; }
    const float t_max  = static_cast<float>(max_tokens);
    const float t_soft = 0.65F * t_max;
    const float t_hard = 0.80F * t_max;
    const float t      = static_cast<float>(thinking_tokens);
    if (t < t_soft) { return 0.0F; }
    const float denom = t_hard - t_soft;
    if (denom <= 0.0F) { return 7.5F; }
    const float frac = std::clamp((t - t_soft) / denom, 0.0F, 1.0F);
    return 7.5F * frac * frac;
}

float OutputSession::think_soft_landing_bias(std::size_t thinking_tokens, std::size_t max_tokens,
                                             std::size_t thinking_budget) noexcept {
    return compute_think_soft_landing_bias(thinking_tokens, max_tokens, thinking_budget);
}

} // namespace qwengine::text
