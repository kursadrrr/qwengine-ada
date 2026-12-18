// Engine-independent parts of the generation service. request_error_to_api_error and the
// outcome mapping are adapted from cinference:src/serve/generation_service.cpp @ 383e5db
// (Apache-2.0, see NOTICE).
#include "serve/generation_service.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <system_error>
#include <vector>

namespace qwengine::serve {
namespace {

class Sha256Hasher {
public:
    void update(const std::uint8_t* data, std::size_t len) noexcept {
        total_bytes_ += static_cast<std::uint64_t>(len);
        std::size_t offset = 0;
        if (buf_len_ > 0) {
            const std::size_t take = std::min(len, std::size_t{64} - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64) {
                process_block(buf_.data());
                buf_len_ = 0;
            }
        }
        while (offset + 64 <= len) {
            process_block(data + offset);
            offset += 64;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_.data(), data + offset, buf_len_);
        }
    }

    [[nodiscard]] std::string final_hex() {
        const std::uint64_t total_bits = total_bytes_ * 8ULL;
        buf_[buf_len_++]               = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_.data() + buf_len_, 0, 64 - buf_len_);
            process_block(buf_.data());
            buf_len_ = 0;
        }
        std::memset(buf_.data() + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + static_cast<std::size_t>(i)] =
                static_cast<std::uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
        }
        process_block(buf_.data());

        static constexpr char kHex[] = "0123456789abcdef";
        std::string hex;
        hex.reserve(64);
        for (const std::uint32_t word : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                hex.push_back(kHex[(word >> shift) & 0xfu]);
            }
        }
        return hex;
    }

private:
    static constexpr std::uint32_t rotr(std::uint32_t x, std::uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void process_block(const std::uint8_t* block) noexcept {
        static constexpr std::array<std::uint32_t, 64> kRoundK = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[4 * i]) << 24) |
                   (static_cast<std::uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<std::uint32_t>(block[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]                   = w[i - 16] + s0 + w[i - 7] + s1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];

        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t s1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch    = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + s1 + ch + kRoundK[i] + w[i];
            const std::uint32_t s0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    std::array<std::uint8_t, 64> buf_{};
    std::size_t buf_len_       = 0;
    std::uint64_t total_bytes_ = 0;
};

} // namespace

ApiError request_error_to_api_error(const qwengine::RequestError& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case qwengine::RequestErrorKind::InvalidRequest:
        error.status = 400;
        error.code   = "invalid_request";
        break;
    case qwengine::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case qwengine::RequestErrorKind::ThinkingBudgetCapacityInsufficient:
        error.param.clear();
        error.status = 400;
        error.code   = "thinking_budget_capacity_insufficient";
        break;
    case qwengine::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case qwengine::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case qwengine::RequestErrorKind::Cancelled:
        error.param.clear();
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case qwengine::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    }
    return error;
}

GenerationOutcome make_generation_outcome(qwengine::GenerationResult result,
                                          double prepare_seconds) {
    GenerationOutcome outcome;
    outcome.text                = std::move(result.content);
    outcome.reasoning           = std::move(result.reasoning);
    outcome.prompt_tokens       = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens   = static_cast<int>(result.generated_token_ids.size());
    outcome.generated_token_ids = std::move(result.generated_token_ids);
    outcome.reasoning_tokens    = static_cast<int>(result.reasoning_tokens);
    outcome.thinking            = result.thinking;
    outcome.finish_reason       = result.finish_reason;
    outcome.matched_stop_string = std::move(result.matched_stop_string);
    outcome.snapshot_id         = std::move(result.snapshot_id);

    GenerationMetrics& metrics = outcome.metrics;
    metrics.prepare_seconds    = prepare_seconds;
    metrics.ttft_seconds =
        prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    metrics.prefill_seconds         = result.timings.prefill_seconds;
    metrics.decode_seconds          = result.timings.decode_seconds;
    metrics.prompt_wall_seconds     = result.timings.prompt_wall_seconds;
    metrics.generation_wall_seconds = result.timings.generation_wall_seconds;
    metrics.total_seconds =
        prepare_seconds + std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    metrics.reused_prompt_tokens        = result.reused_prompt_tokens;
    metrics.state_restore_ms            = result.state_restore_ms;
    metrics.speculative_backend         = result.speculative.backend;
    metrics.speculative_rounds          = result.speculative.rounds;
    metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    metrics.speculative_accepted_per_position = std::move(result.speculative.accepted_per_position);

    outcome.tool_calls      = std::move(result.tool_calls);
    outcome.tool_call_parse = result.tool_call_parse;
    return outcome;
}

std::string compute_file_sha256_hex(const std::filesystem::path& path) {
    if (path.empty()) { return {}; }
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec) { return {}; }
    std::ifstream in(path, std::ios::binary);
    if (!in) { return {}; }
    Sha256Hasher hasher;
    std::vector<char> buffer(256u * 1024u);
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            hasher.update(reinterpret_cast<const std::uint8_t*>(buffer.data()),
                          static_cast<std::size_t>(got));
        }
    }
    if (!in.eof()) { return {}; }
    return hasher.final_hex();
}

std::string compute_overlay_sha256_hex(const std::filesystem::path& overlay_path) {
    if (overlay_path.empty()) { return {}; }
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path resolved = overlay_path;
    if (fs::is_directory(resolved, ec) && !ec &&
        fs::exists(resolved / "overlay.safetensors", ec) && !ec) {
        resolved = resolved / "overlay.safetensors";
    }
    return compute_file_sha256_hex(resolved);
}

} // namespace qwengine::serve
