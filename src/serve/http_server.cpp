// Modified for qwengine from cinference:src/serve/http_server.cpp @ 383e5db. See NOTICE.
// qwengine changes: Chat Completions/models/health routes only; spdlog request and stats lines.
#include "serve/http_server.h"

#include "core/model_dims.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwengine::serve {
namespace {

void write_internal_error(httplib::Response& res, const std::string& message) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = message;
    write_openai_error(res, error);
}

bool parse_bounded_int32(const RequestJson& value, std::int64_t min_inclusive,
                         std::int64_t max_exclusive, std::int32_t& out) {
    if (!value.is_number_integer()) { return false; }
    if (value.is_number_unsigned()) {
        const auto raw = value.get<std::uint64_t>();
        if (min_inclusive > 0 && raw < static_cast<std::uint64_t>(min_inclusive)) { return false; }
        if (raw >= static_cast<std::uint64_t>(max_exclusive)) { return false; }
        out = static_cast<std::int32_t>(raw);
        return true;
    }
    const auto raw = value.get<std::int64_t>();
    if (raw < min_inclusive || raw >= max_exclusive) { return false; }
    out = static_cast<std::int32_t>(raw);
    return true;
}

} // namespace

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger)
    : options_(std::move(options)), logger_(std::move(logger)) {
    // One active request plus the FIFO; one extra worker answers health/models while busy.
    const std::size_t queued_requests = std::size_t(std::max<std::int32_t>(1, options_.engine.max_batch)) + options_.engine.max_pending_requests;
    const std::size_t worker_count    = queued_requests + 1;
    server_.new_task_queue            = [queued_requests, worker_count] {
        return new httplib::ThreadPool(worker_count, worker_count, queued_requests);
    };
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, std::uint64_t id,
                                               std::string summary)
    : owner_(&owner), id_(id), started_(std::chrono::steady_clock::now()) {
    owner_->logger_->info("request {} start {}", id_, summary);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (finished_.exchange(true)) return;
    const auto& m = outcome.metrics;
    const double decode_rate =
        m.generation_wall_seconds > 0.0 && outcome.completion_tokens > 1
            ? (outcome.completion_tokens - 1) / m.generation_wall_seconds
            : 0.0;
    owner_->logger_->info(
        "request {} done prompt={} reused={} completion={} reasoning={} tool_calls={} "
        "ttft={:.3f}s prefill={:.3f}s decode={:.1f} tok/s spec={}/{} total={:.3f}s",
        id_, outcome.prompt_tokens, m.reused_prompt_tokens, outcome.completion_tokens,
        outcome.reasoning_tokens, outcome.tool_calls.size(), m.ttft_seconds, m.prefill_seconds,
        decode_rate, m.speculative_accepted_tokens, m.speculative_draft_tokens,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count());
}

void HttpServer::RequestLifecycle::failure(const std::string& reason) {
    if (finished_.exchange(true)) return;
    owner_->logger_->warn("request {} failed: {}", id_, reason);
}

void HttpServer::RequestLifecycle::response_failure(const std::string& reason) {
    owner_->logger_->warn("request {} response failed: {}", id_, reason);
}

void HttpServer::run_stats_reporter() {
    using Clock                       = std::chrono::steady_clock;
    qwengine::RuntimeStats previous     = service_->runtime_stats();
    Clock::time_point previous_time   = Clock::now();
    const auto interval               = std::chrono::milliseconds(options_.log_stats_interval_ms);
    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_for(lock, interval, [this] { return stats_stopping_; })) break;
        }
        const qwengine::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        const double seconds = std::chrono::duration<double>(now - previous_time).count();
        const auto prefill   = current.computed_prefill_tokens - previous.computed_prefill_tokens;
        const auto decode    = current.committed_decode_tokens - previous.committed_decode_tokens;
        if ((prefill != 0 || decode != 0) && seconds > 0.0) {
            logger_->info("stats prefill {:.1f} tok/s decode {:.1f} tok/s ple-lookups {} waiting {}",
                          prefill / seconds, decode / seconds, current.ple_lookups,
                          current.waiting_requests);
        }
        previous      = current;
        previous_time = now;
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_.max_request_bytes, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id"},
             {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
             {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"}});
        // CORS preflight carries no credentials; answer it without auth.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_openai_request_id(req, res);
        if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (!matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key)) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            write_openai_error(res, error);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_openai_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    logger_->error("{} {}: {}", req.method, req.path, e.error().message);
                }
                write_openai_error(res, e.error());
            } catch (const std::exception& e) {
                logger_->error("{} {}: {}", req.method, req.path, e.what());
                write_internal_error(res, e.what());
            } catch (...) {
                logger_->error("{} {}: unknown error", req.method, req.path);
                write_internal_error(res, "unknown error");
            }
        });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool available       = service_ != nullptr && service_->is_available();
        const bool state_snapshots = available;
        const qwengine::EngineOptions& eng =
            service_ != nullptr ? service_->engine_options() : options_.engine;
        const std::string overlay_path =
            eng.overlay_path.empty() ? std::string{} : eng.overlay_path.string();
        const std::string overlay_sha256 =
            service_ != nullptr ? service_->overlay_sha256() : std::string{};
        const std::uint32_t config_max_pos_emb =
            service_ != nullptr ? service_->config_max_position_embeddings() : 0U;
        res.status = available ? 200 : 503;
        res.set_content(
            nlohmann::json{
                {"status", available ? "ok" : "unavailable"},
                {"state_snapshots", state_snapshots},
                {"fork_supported", state_snapshots},
                {"max_context", eng.max_context},
                {"config_max_position_embeddings", config_max_pos_emb},
                {"dense_bf16_from", eng.dense_bf16 ? 0 : eng.dense_bf16_from},
                {"moe_topk", eng.moe_routing.effective_base_k()},
                {"max_pending_requests", eng.max_pending_requests},
                {"pending_timeout_ms", eng.pending_timeout_ms},
                {"max_concurrent_slots", eng.max_batch},
                {"max_batch", eng.max_batch},
                {"overlay_path", overlay_path},
                {"overlay_sha256", overlay_sha256},
            }
                .dump(),
            "application/json");
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post("/v1/responses",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_responses(req, res);
                 });
    server_.Post("/v1/state/snapshot",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_state_snapshot(req, res);
                 });
    server_.Post("/v1/state/fork",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_state_snapshot(req, res);
                 });
    server_.Get("/v1/state/snapshots",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_state_snapshots_list(req, res);
                });
    server_.Delete(R"(/v1/state/snapshot/(.+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_state_snapshot_delete(req, res);
                   });
    server_.Post("/v1/state/clear",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_state_clear(req, res);
                 });
    server_.Post("/v1/token_logprobs",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_token_logprobs(req, res);
                 });
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    const qwengine::EngineOptions& eng =
        service_ != nullptr ? service_->engine_options() : options_.engine;
    const std::uint32_t config_max_pos_emb =
        service_ != nullptr ? service_->config_max_position_embeddings() : 0U;
    res.set_content(
        make_models_list(options_.model_id, unix_time_now(), eng.max_context, config_max_pos_emb),
        "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != options_.model_id) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    const qwengine::EngineOptions& eng =
        service_ != nullptr ? service_->engine_options() : options_.engine;
    const std::uint32_t config_max_pos_emb =
        service_ != nullptr ? service_->config_max_position_embeddings() : 0U;
    res.set_content(
        make_model_object(options_.model_id, unix_time_now(), eng.max_context, config_max_pos_emb),
        "application/json");
}

void HttpServer::handle_state_snapshot(const httplib::Request& req, httplib::Response& res) {
    using Json       = nlohmann::json;
    RequestJson body = req.body.empty() ? RequestJson::object() : parse_json_body(req);
    if (!body.is_object()) {
        ApiError err{.status = 400, .message = "request body must be a JSON object"};
        write_openai_error(res, err);
        return;
    }

    std::string snapshot_id;
    if (body.contains("snapshot_id") && body.at("snapshot_id").is_string()) {
        snapshot_id = body.at("snapshot_id").get<std::string>();
    } else if (body.contains("snapshot_tag") && body.at("snapshot_tag").is_string()) {
        snapshot_id = body.at("snapshot_tag").get<std::string>();
    } else if (body.contains("branch_tag") && body.at("branch_tag").is_string()) {
        snapshot_id = body.at("branch_tag").get<std::string>();
    }
    std::optional<std::string> parent_snapshot;
    if (body.contains("parent_snapshot") && !body.at("parent_snapshot").is_null()) {
        if (!body.at("parent_snapshot").is_string() ||
            body.at("parent_snapshot").get<std::string>().empty()) {
            ApiError err{.status = 400, .message = "parent_snapshot must be a non-empty string"};
            write_openai_error(res, err);
            return;
        }
        parent_snapshot = body.at("parent_snapshot").get<std::string>();
    }

    std::vector<qwengine::TokenId> prefix_tokens;
    const std::vector<qwengine::TokenId>* tokens_ptr = nullptr;
    std::optional<OpenAIChatRequest> chat_req;
    const GenerationRequest* chat_ptr = nullptr;

    if (body.contains("prefix_tokens") && !body.at("prefix_tokens").is_null()) {
        const RequestJson& arr = body.at("prefix_tokens");
        if (!arr.is_array() || arr.empty()) {
            ApiError err{.status = 400, .message = "prefix_tokens must be a non-empty integer array"};
            write_openai_error(res, err);
            return;
        }
        prefix_tokens.reserve(arr.size());
        for (const RequestJson& v : arr) {
            if (!v.is_number_integer()) {
                ApiError err{.status = 400, .message = "prefix_tokens entries must be integers"};
                write_openai_error(res, err);
                return;
            }
            qwengine::TokenId tok = 0;
            if (!parse_bounded_int32(v, 0, qwengine::dims::kVocab, tok)) {
                ApiError err{.status  = 400,
                             .message = "prefix_tokens entries must be in [0, vocab_size)"};
                write_openai_error(res, err);
                return;
            }
            prefix_tokens.push_back(tok);
        }
        tokens_ptr = &prefix_tokens;
    } else if (body.contains("messages") && !body.at("messages").is_null()) {
        if (!body.contains("model") || body.at("model").is_null()) {
            body["model"] = options_.model_id;
        }
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        chat_req                  = parse_chat_completion_request(body, limits);
        chat_ptr                  = &chat_req->generation;
    }

    const qwengine::StateSnapshotInfo info = service_->create_state_snapshot(
        chat_ptr, tokens_ptr, std::move(snapshot_id), std::move(parent_snapshot));
    res.set_content(Json{{"snapshot_id", info.snapshot_id},
                         {"position", info.position},
                         {"reused_tokens", info.reused_tokens},
                         {"prefilled_tokens", info.prefilled_tokens},
                         {"storage", info.storage},
                         {"snapshot_bytes", info.snapshot_bytes},
                         {"prefill_ms", info.prefill_ms},
                         {"snapshot_ms", info.snapshot_ms}}
                        .dump(),
                    "application/json");
}

void HttpServer::handle_state_snapshots_list(const httplib::Request&, httplib::Response& res) {
    using Json = nlohmann::json;
    const auto list = service_->list_state_snapshots();
    Json arr        = Json::array();
    for (const auto& info : list) {
        arr.push_back(Json{{"snapshot_id", info.snapshot_id},
                           {"position", info.position},
                           {"storage", info.storage},
                           {"snapshot_bytes", info.snapshot_bytes}});
    }
    res.set_content(Json{{"snapshots", std::move(arr)}}.dump(), "application/json");
}

void HttpServer::handle_state_snapshot_delete(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const bool deleted   = service_->delete_state_snapshot(id);
    res.status           = deleted ? 200 : 404;
    res.set_content(nlohmann::json{{"snapshot_id", id}, {"deleted", deleted}}.dump(),
                    "application/json");
}

void HttpServer::handle_state_clear(const httplib::Request&, httplib::Response& res) {
    service_->clear_state_snapshots();
    res.set_content(nlohmann::json{{"cleared", true}}.dump(), "application/json");
}

void HttpServer::handle_token_logprobs(const httplib::Request& req, httplib::Response& res) {
    using Json       = nlohmann::json;
    RequestJson body = parse_json_body(req);
    if (!body.is_object()) {
        ApiError err{.status = 400, .message = "request body must be a JSON object"};
        write_openai_error(res, err);
        return;
    }
    std::int32_t start_idx = 1;
    if (body.contains("start_idx") && !body.at("start_idx").is_null()) {
        const RequestJson& sv = body.at("start_idx");
        if (!sv.is_number_integer()) {
            ApiError err{.status = 400, .message = "start_idx must be an integer"};
            write_openai_error(res, err);
            return;
        }
        if (!parse_bounded_int32(
                sv, 1, std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1, start_idx)) {
            ApiError err{.status = 400, .message = "start_idx is out of range"};
            write_openai_error(res, err);
            return;
        }
    }

    float temperature = 1.0f;
    if (body.contains("temperature") && !body.at("temperature").is_null()) {
        const RequestJson& tv = body.at("temperature");
        if (!tv.is_number()) {
            ApiError err{.status = 400, .message = "temperature must be a number"};
            write_openai_error(res, err);
            return;
        }
        const double td = tv.get<double>();
        if (!std::isfinite(td) || td <= 0.0 || td > 5.0) {
            ApiError err{.status = 400, .message = "temperature must be in (0, 5]"};
            write_openai_error(res, err);
            return;
        }
        temperature = static_cast<float>(td);
    }
    std::int32_t top_k = 0;
    if (body.contains("top_k") && !body.at("top_k").is_null()) {
        const RequestJson& kv = body.at("top_k");
        if (!kv.is_number_integer()) {
            ApiError err{.status = 400, .message = "top_k must be an integer"};
            write_openai_error(res, err);
            return;
        }
        if (!parse_bounded_int32(kv, 0, 21, top_k)) {
            ApiError err{.status = 400, .message = "top_k must be in [0, 20]"};
            write_openai_error(res, err);
            return;
        }
    }

    qwengine::TokenLogprobsResult result;
    if (body.contains("token_ids") && !body.at("token_ids").is_null()) {
        const RequestJson& arr = body.at("token_ids");
        if (!arr.is_array() || arr.size() < 2) {
            ApiError err{.status = 400, .message = "token_ids must be an array of >= 2 integers"};
            write_openai_error(res, err);
            return;
        }
        std::vector<qwengine::TokenId> ids;
        ids.reserve(arr.size());
        for (const RequestJson& v : arr) {
            if (!v.is_number_integer()) {
                ApiError err{.status = 400, .message = "token_ids entries must be integers"};
                write_openai_error(res, err);
                return;
            }
            qwengine::TokenId tok = 0;
            if (!parse_bounded_int32(v, 0, qwengine::dims::kVocab, tok)) {
                ApiError err{.status  = 400,
                             .message = "token_ids entries must be in [0, vocab_size)"};
                write_openai_error(res, err);
                return;
            }
            ids.push_back(tok);
        }
        result = service_->compute_token_logprobs(std::move(ids), start_idx, {}, temperature, top_k);
    } else if (body.contains("messages") && !body.at("messages").is_null()) {
        if (!body.contains("model") || body.at("model").is_null()) {
            body["model"] = options_.model_id;
        }
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        OpenAIChatRequest parsed  = parse_chat_completion_request(body, limits);
        result                    = service_->compute_chat_token_logprobs(parsed.generation, start_idx, temperature, top_k);
    } else {
        ApiError err{.status = 400, .message = "token_ids or messages is required"};
        write_openai_error(res, err);
        return;
    }

    res.set_content(Json{{"token_ids", result.token_ids},
                         {"start_idx", result.start_idx},
                         {"logprobs", result.logprobs},
                         {"reused_tokens", result.reused_tokens},
                         {"elapsed_ms", result.elapsed_ms}}
                        .dump(),
                    "application/json");
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    service_ = &service;
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    logger_->info("serving {} on http://{}:{}/v1", options_.model_id, options_.host,
                  options_.port);
    if (options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

} // namespace qwengine::serve
