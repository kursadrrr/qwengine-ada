// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "core/safetensors.h"
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "serve/generation_service.h"
#include "serve/openai_chat.h"
#include "serve/openai_responses.h"
#include "serve/serve_options.h"
#include "serve/translate.h"
#include "text/frontend.h"
#include "text/output_session.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    // Default EngineOptions leaves moe_routing.top_k unset (0 = inherit model config.json).
    {
        EngineOptions def;
        def.model_dir = "/tmp/fake";
        require(def.moe_routing.top_k == 0 && !def.moe_routing.is_explicit() &&
                    def.moe_routing.effective_base_k() == 8 &&
                    def.moe_routing.effective_max_k() == 8,
                "default EngineOptions moe_routing must be unset (0) with effective 8");
        serve::validate_engine_options(def);

        // Precedence: explicit CLI/API > env > model config.json num_experts_per_tok.
        const auto r_cfg12 = resolve_moe_routing(def.moe_routing, /*model_top_k=*/12);
        require(!r_cfg12.invalid_env_topk && !r_cfg12.invalid_env_entropy_topk &&
                    r_cfg12.config.top_k == 12 && r_cfg12.config.effective_base_k() == 12 &&
                    r_cfg12.config.effective_max_k() == 12 && !r_cfg12.config.entropy_enabled(),
                "unset moe_routing must inherit model config top_k=12");

        const auto r_cfg8 = resolve_moe_routing(def.moe_routing, /*model_top_k=*/8);
        require(r_cfg8.config.top_k == 8 && r_cfg8.config.effective_base_k() == 8 &&
                    r_cfg8.config.effective_max_k() == 8,
                "unset moe_routing must inherit model config top_k=8");

        const auto r_env10 = resolve_moe_routing(def.moe_routing, /*model_top_k=*/12, "10", nullptr);
        require(!r_env10.invalid_env_topk && r_env10.config.top_k == 10 &&
                    r_env10.config.effective_base_k() == 10 &&
                    r_env10.config.effective_max_k() == 10,
                "QWENGINE_MOE_TOPK must override model config top_k");

        const auto r_env_ent =
            resolve_moe_routing(def.moe_routing, /*model_top_k=*/12, nullptr, "8,14,1.6");
        require(!r_env_ent.invalid_env_entropy_topk && r_env_ent.config.entropy_enabled() &&
                    r_env_ent.config.effective_base_k() == 8 &&
                    r_env_ent.config.effective_max_k() == 14 &&
                    std::abs(r_env_ent.config.entropy_threshold - 1.6f) < 1e-5f,
                "QWENGINE_MOE_ENTROPY_TOPK must apply when CLI unset");

        MoeRoutingConfig cli_top8;
        cli_top8.top_k = 8;
        const auto r_cli_over_env_and_cfg =
            resolve_moe_routing(cli_top8, /*model_top_k=*/12, "14", "8,16,1.5");
        require(r_cli_over_env_and_cfg.config.top_k == 8 &&
                    r_cli_over_env_and_cfg.config.effective_base_k() == 8 &&
                    !r_cli_over_env_and_cfg.config.entropy_enabled(),
                "explicit --moe-topk 8 must override both env and config top_k=12");

        MoeRoutingConfig cli_ent_only;
        cli_ent_only.entropy_base_k    = 8;
        cli_ent_only.entropy_boost_k   = 16;
        cli_ent_only.entropy_threshold = 1.8f;
        const auto r_cli_ent = resolve_moe_routing(cli_ent_only, /*model_top_k=*/12, "10", nullptr);
        require(r_cli_ent.config.top_k == 12 && r_cli_ent.config.entropy_enabled() &&
                    r_cli_ent.config.effective_base_k() == 8 &&
                    r_cli_ent.config.effective_max_k() == 16,
                "explicit --moe-entropy-topk must take precedence over QWENGINE_MOE_TOPK");

        const auto r_bad_env =
            resolve_moe_routing(def.moe_routing, /*model_top_k=*/12, "99", "bad");
        require(r_bad_env.invalid_env_topk && r_bad_env.invalid_env_entropy_topk &&
                    r_bad_env.config.top_k == 12 && !r_bad_env.config.entropy_enabled(),
                "invalid env overrides must fall back to model config top_k");

        MoeRoutingConfig http_top12;
        http_top12.top_k = 12;
        require(r_cfg12.config.equivalent_to(http_top12) &&
                    !r_cfg12.config.equivalent_to(r_cfg8.config) &&
                    !r_cfg12.config.equivalent_to(r_env_ent.config),
                "MoeRoutingConfig::equivalent_to mismatch");
    }

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--overlay", "/tmp/ov.safetensors",
                          "--prefill-chunk", "512", "--ctx", "8192",
                          "--moe-topk", "12", "--moe-entropy-topk", "8,16,1.8"};
    int i = 0;
    while (i < 12) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.overlay_path == "/tmp/ov.safetensors" &&
                opts.prefill_chunk == 512 && opts.max_context == 8192 &&
                opts.moe_routing.top_k == 12 && opts.moe_routing.entropy_base_k == 8 &&
                opts.moe_routing.entropy_boost_k == 16 &&
                std::abs(opts.moe_routing.entropy_threshold - 1.8f) < 1e-5f,
            "parsed EngineOptions");
    std::cout << "  reasoning_effort & cli_common ok\n";
}

void write_test_safetensors(const std::filesystem::path& path,
                            const std::vector<std::tuple<std::string, std::string,
                                                         std::vector<std::int64_t>,
                                                         std::vector<std::byte>>>& tensors) {
    nlohmann::json header = nlohmann::json::object();
    std::uint64_t offset  = 0;
    for (const auto& [name, dtype, shape, bytes] : tensors) {
        header[name] = {{"dtype", dtype},
                        {"shape", shape},
                        {"data_offsets", {offset, offset + bytes.size()}}};
        offset += bytes.size();
    }
    std::string header_str = header.dump();
    while (header_str.size() % 8 != 0) header_str.push_back(' ');
    const std::uint64_t hlen = header_str.size();
    std::ofstream out(path, std::ios::binary);
    require(bool(out), "open test safetensors");
    unsigned char len8[8];
    for (int i = 0; i < 8; ++i) len8[i] = static_cast<unsigned char>((hlen >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<const char*>(len8), 8);
    out.write(header_str.data(), std::streamsize(header_str.size()));
    for (const auto& [name, dtype, shape, bytes] : tensors) {
        if (!bytes.empty()) {
            out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        }
    }
    require(bool(out), "write test safetensors");
}

void test_safetensors_overlay() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "qwengine_overlay_unit_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    auto make_bf16 = [](std::uint16_t fill, std::size_t count) {
        std::vector<std::byte> b(count * 2);
        for (std::size_t i = 0; i < count; ++i) {
            b[2 * i]     = static_cast<std::byte>(fill & 0xffu);
            b[2 * i + 1] = static_cast<std::byte>((fill >> 8) & 0xffu);
        }
        return b;
    };

    auto make_f32 = [](float v) {
        std::vector<std::byte> b(sizeof(float));
        std::memcpy(b.data(), &v, sizeof(float));
        return b;
    };

    const fs::path base_path = dir / "model.safetensors";
    write_test_safetensors(
        base_path,
        {
            {"lm_head.weight", "BF16", {2, 4}, make_bf16(0x3f80, 8)},
            {"model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", {2, 4},
             make_bf16(0x3f80, 8)},
            {"model.language_model.layers.0.linear_attn.in_proj_z.weight", "BF16", {2, 4},
             make_bf16(0x4000, 8)},
            {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight", "U8", {4},
             std::vector<std::byte>(4, std::byte{0x11})},
            {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", "F8_E4M3", {2},
             std::vector<std::byte>(2, std::byte{0x38})},
            {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", "F32", {},
             make_f32(0.25f)},
        });

    const fs::path ov_path = dir / "overlay.safetensors";
    write_test_safetensors(
        ov_path,
        {
            {"lm_head.weight", "BF16", {2, 4}, make_bf16(0x4040, 8)},
            {"model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", {2, 4},
             make_bf16(0x4080, 8)},
        });

    SafetensorsModel sf(dir);
    require(sf.apply_overlay(ov_path) == 2, "overlay override count");
    const auto lm = sf.read("lm_head.weight");
    require(lm[0] == std::byte{0x40} && lm[1] == std::byte{0x40}, "lm_head overridden");
    const auto qkv = sf.read("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
    require(qkv[0] == std::byte{0x80} && qkv[1] == std::byte{0x40}, "in_proj_qkv overridden");
    const auto z = sf.read("model.language_model.layers.0.linear_attn.in_proj_z.weight");
    require(z[0] == std::byte{0x00} && z[1] == std::byte{0x40}, "in_proj_z preserved from base");
    const auto exp = sf.read("model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
    require(exp[0] == std::byte{0x11}, "expert shard untouched before expert overlay");

    // Allow NVFP4 routed expert overrides when name, dtype, and shape match base.
    const fs::path exp_ov = dir / "expert_overlay.safetensors";
    write_test_safetensors(
        exp_ov,
        {
            {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight", "U8", {4},
             std::vector<std::byte>(4, std::byte{0x22})},
            {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", "F8_E4M3", {2},
             std::vector<std::byte>(2, std::byte{0x40})},
            {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", "F32", {},
             make_f32(0.5f)},
        });
    require(sf.apply_overlay(exp_ov) == 3, "expert overlay override count");
    const auto exp2 = sf.read("model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
    require(exp2[0] == std::byte{0x22}, "expert weight overridden");
    const auto exps = sf.read("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale");
    require(exps[0] == std::byte{0x40}, "expert weight_scale overridden");
    const auto exps2 = sf.read("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2");
    float s2_val = 0.0f;
    std::memcpy(&s2_val, exps2.data(), sizeof(float));
    require(s2_val == 0.5f, "expert weight_scale_2 overridden");

    // Reject unknown expert tensor name.
    const fs::path bad_unknown = dir / "bad_unknown.safetensors";
    write_test_safetensors(
        bad_unknown, {{"model.language_model.layers.0.mlp.experts.999.gate_proj.weight", "U8", {4},
                       std::vector<std::byte>(4, std::byte{0x33})}});
    bool threw = false;
    try {
        (void)sf.apply_overlay(bad_unknown);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "overlay must reject unknown expert tensor");

    // Reject dtype mismatch on expert tensor.
    const fs::path bad_dtype = dir / "bad_dtype.safetensors";
    write_test_safetensors(
        bad_dtype, {{"model.language_model.layers.0.mlp.experts.0.gate_proj.weight", "BF16", {4},
                     make_bf16(0x3f80, 4)}});
    threw = false;
    try {
        (void)sf.apply_overlay(bad_dtype);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "overlay must reject dtype mismatch");

    // Reject shape mismatch.
    const fs::path bad_shape = dir / "bad_shape.safetensors";
    write_test_safetensors(bad_shape, {{"lm_head.weight", "BF16", {4, 2}, make_bf16(0x3f80, 8)}});
    threw = false;
    try {
        (void)sf.apply_overlay(bad_shape);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "overlay must reject shape mismatch");

    fs::remove_all(dir, ec);
    std::cout << "  safetensors overlay ok\n";
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");
    // Hybrid DFlash2: adaptive intermediate width k=1..7 + recovery probing from plain decode.
    engine::SpeculationController hctrl(engine::SpeculationMode::Auto,
                                        engine::SpeculationController::kMaxDflashDrafts,
                                        engine::SpeculationController::kMaxLookupDrafts,
                                        /*hybrid_offload=*/true);
    hctrl.record_step(1, 0.010, 0.0);
    hctrl.record_step(8, 0.025, 0.0);
    for (int i = 0; i < 40; ++i) hctrl.record_mtp_outcome(7, 1);  // low ~0.5/0.0 acceptance
    auto hd = hctrl.decide(7, 0, 0.0f);
    require(hd.source == engine::SpecSource::Mtp && hd.k < 7,
            "hybrid DFlash2 should adapt down to narrower k instead of dying");
    // Even if forced to None by 0% acceptance, recovery probe must re-test DFlash2.
    for (int i = 0; i < 80; ++i) hctrl.record_mtp_outcome(7, 0);
    bool probed = false;
    for (int i = 0; i < 140; ++i) {
        auto pd = hctrl.decide(7, 0, 0.0f);
        if (pd.probe && pd.source == engine::SpecSource::Mtp) {
            probed = true;
            break;
        }
    }
    require(probed, "hybrid DFlash2 must probe to recover from temporary plain-decode dip");
    std::cout << "  speculation_controller ok\n";
}

void test_qwen4_frontend_if_present() {
    std::filesystem::path tok_dir;
    if (const char* env = std::getenv("QWENGINE_TOKENIZER_DIR"); env != nullptr && env[0] != '\0') {
        tok_dir = env;
    } else if (std::filesystem::exists(
                   "/srv/ssd-large/share/models/Qwen4-35B-A3B-NVFP4-Abliterated/tokenizer-compat/tokenizer.json")) {
        tok_dir = "/srv/ssd-large/share/models/Qwen4-35B-A3B-NVFP4-Abliterated/tokenizer-compat";
    } else {
        tok_dir = "/mnt/data/qwen4/nvfp4/tokenizer-compat";
    }
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    // Verify thinking loop guard ignores diverse reasoning and catches degenerate repeating loops.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "hi"});
        pi.options.reasoning_effort = ReasoningEffort::High;
        auto prepared               = fe.prepare(pi);
        ThinkingControlOptions tc;
        tc.budget = 4096;
        auto sess = fe.make_output_session(prepared, fe.default_stop_policy(), OutputOptions{}, tc);
        // 1) Feed 600 distinct ordinary tokens -> must NOT trigger loop control.
        std::vector<TokenId> diverse;
        diverse.reserve(600);
        for (TokenId id = 100; id < 700; ++id) { diverse.push_back(id); }
        auto d1 = sess.preview_model(diverse, 8192, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(d1.continuation == text::ContinuationAction::Decode,
                "diverse thinking tokens must not trigger loop guard");
        // 2) Now feed a 12-token phrase repeated 35 times (420 tokens) -> MUST trigger ApplyTargetControl.
        std::vector<TokenId> loop_block;
        loop_block.reserve(420);
        for (int rep = 0; rep < 35; ++rep) {
            for (TokenId k = 0; k < 12; ++k) { loop_block.push_back(50 + k); }
        }
        auto d2 = sess.preview_model(loop_block, 8192 - 600, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(d2.continuation == text::ContinuationAction::ApplyTargetControl,
                "degenerate thinking loop must trigger graceful ApplyTargetControl");
    }
    // 5. Implicit <tool_call> inside <think> (forgotten </think>) must transition cleanly to tool call.
    {
        auto sess = fe.make_output_session(p_tool, fe.default_stop_policy(), OutputOptions{}, ThinkingControlOptions{});
        const std::string sim =
            "I will check NYC weather now:<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
        auto ids = fe.tokenize_text(sim);
        std::string reasoning, content;
        for (TokenId id : ids) {
            auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 128, FinishReason::OutputLimit);
            for (const auto& delta : sess.commit_preview()) {
                (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
            }
            if (dec.finished()) break;
        }
        auto calls = sess.take_tool_calls();
        require(reasoning.find("NYC weather") != std::string::npos, "implicit tool_call reasoning mismatch");
        require(calls.size() == 1 && calls[0].name == "get_weather",
                "implicit <tool_call> inside <think> must still parse as real tool call");
        require(calls[0].arguments_json.find("NYC") != std::string::npos, "implicit tool_call args mismatch");
    }
    // 6. Premature <|im_end|> inside <think> must trigger ApplyTargetControl instead of output=0 stop.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "hi"});
        pi.options.reasoning_effort = ReasoningEffort::High;
        auto prepared               = fe.prepare(pi);
        auto sess = fe.make_output_session(prepared, fe.default_stop_policy(), OutputOptions{}, ThinkingControlOptions{});
        auto prem = fe.tokenize_text("Halfway through thinking...<|im_end|>");
        auto dec  = sess.preview_model(prem, 512, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(!dec.finished() && dec.continuation == text::ContinuationAction::ApplyTargetControl,
                "premature <|im_end|> inside <think> must trigger ApplyTargetControl");
        require(dec.accepted_tokens + 1U == prem.size(),
                "premature <|im_end|> itself must not be accepted");
        auto ctrl = sess.pending_control_tokens();
        require(!ctrl.empty(), "pending thinking control tokens must be non-empty");
        auto dctrl = sess.preview_control(ctrl, 256);
        (void)sess.commit_preview();
        require(!dctrl.finished(), "control close must keep generation open for answer");
        auto ans = fe.tokenize_text("Final answer.<|im_end|>");
        std::string content;
        auto dans = sess.preview_model(ans, 200, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            if (delta.channel == OutputChannel::Content) content += delta.text;
        }
        require(dans.finish_reason == FinishReason::StopToken && content == "Final answer.",
                "answer after premature-EOS recovery must succeed cleanly");
    }
    // 7. reasoning_effort aliases medium/max/minimal in chat_template_kwargs must normalize without 400.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "hi"});
        pi.options.chat_template_kwargs_json = R"({"reasoning_effort":"medium"})";
        auto p_med = fe.prepare(pi);
        require(p_med.starts_in_reasoning, "medium reasoning_effort should normalize to high");
    }
    // 8. Harvest-only disable_thinking_control bypasses premature-EOS, loop guard, and budget close.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "hi"});
        pi.options.reasoning_effort = ReasoningEffort::High;
        auto prepared               = fe.prepare(pi);
        ThinkingControlOptions tc;
        tc.disable_thinking_control = true;
        auto sess = fe.make_output_session(prepared, fe.default_stop_policy(), OutputOptions{}, tc);
        auto prem = fe.tokenize_text("Halfway through thinking...<|im_end|>");
        auto dec  = sess.preview_model(prem, 512, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(dec.finished() && dec.finish_reason == FinishReason::StopToken &&
                    !sess.thinking_stats().applied,
                "disable_thinking_control must allow premature <|im_end|> without synthetic </think>");

        auto sess_loop =
            fe.make_output_session(prepared, fe.default_stop_policy(), OutputOptions{}, tc);
        std::vector<TokenId> loop_block;
        loop_block.reserve(600);
        for (int rep = 0; rep < 50; ++rep) {
            for (TokenId k = 0; k < 12; ++k) { loop_block.push_back(50 + k); }
        }
        auto dloop = sess_loop.preview_model(loop_block, 4096, FinishReason::OutputLimit);
        (void)sess_loop.commit_preview();
        require(dloop.continuation == text::ContinuationAction::Decode &&
                    !sess_loop.thinking_stats().applied,
                "disable_thinking_control must bypass loop guard");
    }
    std::cout << "  qwen4 frontend + reasoning + loop-guard + tool-call + recovery ok\n";
}

void test_openai_responses_protocol() {
    using Json = serve::RequestJson;
    const Json req_json = Json::parse(R"({
        "model": "Qwen4-35B-A3B-Uncensored",
        "stream": true,
        "instructions": "Be concise.",
        "reasoning": {"effort": "xhigh", "budget_tokens": 24576},
        "chat_template_kwargs": {"reasoning_effort": "xhigh", "enable_thinking": true, "preserve_thinking": false},
        "temperature": 0.65,
        "top_p": 0.95,
        "extra_params": {"top_k": 20, "min_p": 0.02, "presence_penalty": 0.4},
        "max_output_tokens": 36864,
        "store": false,
        "parallel_tool_calls": false,
        "tools": [
            {
                "type": "function",
                "name": "exec_command",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
                "strict": true
            },
            {"type": "web_search"}
        ],
        "input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Check files"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Let me list files."}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Listing now."}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "exec_command", "arguments": "{\"cmd\":\"ls\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "README.md"}
        ]
    })");

    serve::RequestLimits limits;
    limits.default_max_tokens = 8192;
    auto parsed               = serve::parse_responses_request(req_json, limits);
    require(parsed.model == "Qwen4-35B-A3B-Uncensored", "responses model mismatch");
    require(parsed.stream, "responses stream mismatch");
    require(parsed.generation.max_tokens == 36864, "responses max_output_tokens mismatch");
    require(parsed.generation.reasoning_effort == ReasoningEffort::XHigh, "responses effort mismatch");
    require(parsed.generation.enable_thinking == true, "responses enable_thinking mismatch");
    require(parsed.generation.preserve_thinking == false, "responses preserve_thinking mismatch");
    require(parsed.generation.thinking_budget == 24576U, "responses thinking_budget mismatch");
    require(parsed.generation.sampling.top_k == 20, "responses extra_params top_k mismatch");
    require(parsed.generation.sampling.min_p && std::abs(*parsed.generation.sampling.min_p - 0.02) < 1e-6,
            "responses extra_params min_p mismatch");
    require(parsed.generation.sampling.presence_penalty &&
                std::abs(*parsed.generation.sampling.presence_penalty - 0.4) < 1e-6,
            "responses extra_params presence_penalty mismatch");
    require(parsed.generation.tools.size() == 1 && parsed.generation.tools[0].name == "exec_command",
            "responses flat tool parsing failed");
    // instructions(System) + user + merged assistant(reasoning+text+tool_call) + tool = 4 turns
    require(parsed.generation.messages.size() == 4, "responses message merging count mismatch");
    require(parsed.generation.messages[0].role == ChatRole::System, "turn 0 should be system");
    require(parsed.generation.messages[1].role == ChatRole::User, "turn 1 should be user");
    require(parsed.generation.messages[1].content.size() == 2 &&
                parsed.generation.messages[1].content[0].text == "Check files" &&
                parsed.generation.messages[1].content[1].kind == serve::ContentPartKind::ImageUrl &&
                parsed.generation.messages[1].content[1].media_url == "data:image/png;base64,AAAA",
            "native image part parsing mismatch");
    require(parsed.generation.messages[2].role == ChatRole::Assistant, "turn 2 should be assistant");
    require(parsed.generation.messages[2].reasoning_content == "Let me list files.",
            "merged assistant reasoning mismatch");
    require(parsed.generation.messages[2].content.size() == 1 &&
                parsed.generation.messages[2].content[0].text == "Listing now.",
            "merged assistant content mismatch");
    require(parsed.generation.messages[2].tool_calls.size() == 1 &&
                parsed.generation.messages[2].tool_calls[0].id == "call_1",
            "merged assistant tool_call mismatch");
    require(parsed.generation.messages[3].role == ChatRole::Tool &&
                parsed.generation.messages[3].tool_call_id == "call_1",
            "turn 3 should be tool");

    // Verify non-streaming and streaming response encoding.
    serve::GenerationOutcome outcome;
    outcome.prompt_tokens                    = 100;
    outcome.completion_tokens                = 25;
    outcome.reasoning_tokens                 = 10;
    outcome.metrics.reused_prompt_tokens     = 50;
    outcome.reasoning                        = "Checking output.";
    outcome.text                             = "Found README.md.";
    outcome.finish_reason                    = FinishReason::StopToken;
    outcome.tool_calls.push_back(GeneratedToolCall{"exec_command", R"({"cmd":"pwd"})"});

    auto identity = serve::make_openai_responses_identity(parsed.model);
    auto sync_str = serve::make_responses_response(identity, outcome);
    auto sync_obj = nlohmann::json::parse(sync_str);
    require(sync_obj["object"] == "response" && sync_obj["status"] == "completed",
            "sync response envelope mismatch");
    require(sync_obj["output"].size() == 3, "sync response output items mismatch");
    require(sync_obj["output"][0]["type"] == "reasoning", "sync output 0 should be reasoning");
    require(sync_obj["output"][1]["type"] == "message", "sync output 1 should be message");
    require(sync_obj["output"][2]["type"] == "function_call" &&
                sync_obj["output"][2]["name"] == "exec_command",
            "sync output 2 should be function_call");
    require(sync_obj["usage"]["input_tokens"] == 100 &&
                sync_obj["usage"]["input_tokens_details"]["cached_tokens"] == 50,
            "sync usage mismatch");

    serve::OpenAIResponsesStream stream(identity);
    std::string sse;
    for (const auto& ev : stream.start()) { sse += ev; }
    for (const auto& ev : stream.reasoning_delta("Checking ")) { sse += ev; }
    for (const auto& ev : stream.reasoning_delta("output.")) { sse += ev; }
    for (const auto& ev : stream.content_delta("Found README.md.")) { sse += ev; }
    for (const auto& ev : stream.finish(outcome)) { sse += ev; }
    require(sse.find("event: response.created\n") != std::string::npos, "missing response.created");
    require(sse.find("event: response.reasoning_text.delta\n") != std::string::npos,
            "missing reasoning delta");
    require(sse.find("event: response.output_text.delta\n") != std::string::npos,
            "missing output_text delta");
    require(sse.find("event: response.function_call_arguments.done\n") != std::string::npos,
            "missing function_call_arguments.done");
    require(sse.find("event: response.completed\n") != std::string::npos,
            "missing response.completed");
    std::cout << "  openai_responses protocol ok\n";
}

void test_chat_extensions() {
    using Json = serve::RequestJson;
    const Json req_json = Json::parse(R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Solve x^2 = 9."}],
        "moe_topk": 12,
        "moe_entropy_topk": "8,16,1.75",
        "parent_snapshot": "root_1",
        "snapshot_tag": "branch_a",
        "fork_from_prefix": true
    })");
    serve::RequestLimits limits;
    auto parsed = serve::parse_chat_completion_request(req_json, limits);
    require(parsed.generation.moe_routing.has_value(), "moe_routing parsed");
    require(parsed.generation.moe_routing->top_k == 12 &&
                parsed.generation.moe_routing->entropy_base_k == 8 &&
                parsed.generation.moe_routing->entropy_boost_k == 16 &&
                std::abs(parsed.generation.moe_routing->entropy_threshold - 1.75f) < 1e-5f,
            "moe_routing values mismatch");
    require(parsed.generation.parent_snapshot == std::optional<std::string>("root_1"),
            "parent_snapshot mismatch");
    require(parsed.generation.snapshot_tag == std::optional<std::string>("branch_a"),
            "snapshot_tag mismatch");
    require(parsed.generation.fork_from_prefix, "fork_from_prefix mismatch");

    // Harvest-only disable_thinking_control + return_token_ids + thinking_control_applied.
    const Json harvest_json = Json::parse(R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Prove it."}],
        "disable_thinking_control": true,
        "return_token_ids": true
    })");
    auto parsed_harvest = serve::parse_chat_completion_request(harvest_json, limits);
    require(parsed_harvest.generation.disable_thinking_control,
            "top-level disable_thinking_control parsed");
    require(parsed_harvest.return_token_ids, "top-level return_token_ids parsed");
    serve::ServeOptions srv_opts;
    srv_opts.default_thinking_budget = 2048U;
    const auto sem = serve::resolve_prompt_semantics(parsed_harvest.generation, srv_opts);
    const auto ropt = serve::to_request_options(parsed_harvest.generation, srv_opts, sem);
    require(ropt.execution.thinking.disable_thinking_control && !ropt.execution.thinking.budget,
            "disable_thinking_control must propagate and suppress default thinking_budget");

    // chat_template_kwargs spelling should also work and be stripped from template kwargs.
    const Json kw_harvest = Json::parse(R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Prove it."}],
        "chat_template_kwargs": {"disable_thinking_control": true}
    })");
    auto parsed_kw = serve::parse_chat_completion_request(kw_harvest, limits);
    require(parsed_kw.generation.disable_thinking_control,
            "chat_template_kwargs disable_thinking_control parsed");
    require(parsed_kw.generation.chat_template_kwargs_json.find("disable_thinking_control") ==
                std::string::npos,
            "disable_thinking_control must be stripped from chat_template_kwargs");

    // Response serialization: usage.thinking_control_applied + optional choices[0].token_ids.
    serve::GenerationOutcome outcome;
    outcome.prompt_tokens       = 12;
    outcome.completion_tokens   = 3;
    outcome.generated_token_ids = {10, 20, 30};
    outcome.text                = "ok";
    outcome.finish_reason       = FinishReason::StopToken;
    outcome.thinking.applied    = true;
    const auto cid              = serve::make_openai_chat_response_identity("qwen4-35b-a3b");
    const auto resp_no_ids = nlohmann::json::parse(
        serve::make_chat_completion_response(cid, outcome, /*return_token_ids=*/false));
    require(resp_no_ids["usage"]["thinking_control_applied"] == true,
            "usage.thinking_control_applied mismatch");
    require(!resp_no_ids["choices"][0].contains("token_ids"),
            "token_ids must be omitted when return_token_ids=false");
    const auto resp_with_ids = nlohmann::json::parse(
        serve::make_chat_completion_response(cid, outcome, /*return_token_ids=*/true));
    require(resp_with_ids["choices"][0]["token_ids"] == nlohmann::json({10, 20, 30}),
            "choices[0].token_ids mismatch when return_token_ids=true");

    // Streaming return_token_ids: emitted on terminal finish chunk when true, omitted when false.
    {
        auto parse_sse_json = [](const std::string& ev) -> nlohmann::json {
            const std::string prefix = "data: ";
            require(ev.starts_with(prefix), "SSE event must start with data:");
            std::string body = ev.substr(prefix.size());
            while (!body.empty() && (body.back() == '\n' || body.back() == '\r')) body.pop_back();
            return nlohmann::json::parse(body);
        };

        // Case A: return_token_ids = false -> omitted on every chunk.
        serve::OpenAIChatStream s_no_ids(cid, /*include_usage=*/true, false, false, false);
        std::vector<std::string> evs;
        evs.push_back(s_no_ids.start());
        evs.push_back(s_no_ids.content_delta("ok"));
        for (auto& e : s_no_ids.finish(outcome)) evs.push_back(std::move(e));
        require(evs.back() == "data: [DONE]\n\n", "stream must terminate with [DONE]");
        for (std::size_t idx = 0; idx + 1 < evs.size(); ++idx) {
            const auto j = parse_sse_json(evs[idx]);
            if (!j["choices"].empty()) {
                require(!j["choices"][0].contains("token_ids"),
                        "stream chunk must omit token_ids when return_token_ids=false");
            }
        }

        // Case B: return_token_ids = true with include_usage = true -> on terminal finish chunk only.
        serve::OpenAIChatStream s_with_ids(cid, /*include_usage=*/true, false, false, true);
        std::vector<std::string> evs_id;
        evs_id.push_back(s_with_ids.start());
        evs_id.push_back(s_with_ids.content_delta("ok"));
        for (auto& e : s_with_ids.finish(outcome)) evs_id.push_back(std::move(e));
        require(evs_id.back() == "data: [DONE]\n\n", "stream with ids must end with [DONE]");
        bool saw_terminal_ids = false;
        bool saw_usage_ctrl   = false;
        for (std::size_t idx = 0; idx + 1 < evs_id.size(); ++idx) {
            const auto j = parse_sse_json(evs_id[idx]);
            if (!j["choices"].empty()) {
                const auto& ch = j["choices"][0];
                if (ch["finish_reason"].is_null()) {
                    require(!ch.contains("token_ids"),
                            "non-terminal stream chunk must not carry token_ids");
                } else {
                    require(ch.contains("token_ids") &&
                                ch["token_ids"] == nlohmann::json({10, 20, 30}),
                            "terminal stream chunk choices[0].token_ids mismatch");
                    saw_terminal_ids = true;
                }
            } else if (j.contains("usage") && j["usage"].is_object()) {
                require(j["usage"]["thinking_control_applied"] == true,
                        "stream usage.thinking_control_applied mismatch");
                saw_usage_ctrl = true;
            }
        }
        require(saw_terminal_ids && saw_usage_ctrl, "stream must emit terminal token_ids and usage");

        // Case C: return_token_ids = true with tool_calls -> on finish_reason="tool_calls" chunk.
        serve::GenerationOutcome tc_outcome = outcome;
        tc_outcome.tool_calls.push_back(GeneratedToolCall{"lookup", R"({"q":"x"})"});
        serve::OpenAIChatStream s_tc(cid, /*include_usage=*/false, false, false, true);
        (void)s_tc.start();
        const auto tc_evs = s_tc.finish(tc_outcome);
        bool saw_tc_ids   = false;
        for (std::size_t idx = 0; idx + 1 < tc_evs.size(); ++idx) {
            const auto j = parse_sse_json(tc_evs[idx]);
            const auto& ch = j["choices"][0];
            if (ch["finish_reason"] == "tool_calls") {
                require(ch.contains("token_ids") &&
                            ch["token_ids"] == nlohmann::json({10, 20, 30}),
                        "tool_calls terminal chunk must carry token_ids");
                saw_tc_ids = true;
            }
        }
        require(saw_tc_ids, "tool_calls stream must emit terminal token_ids");

        // Case D: return_token_ids = true with empty generation -> empty array [].
        serve::GenerationOutcome empty_outcome;
        empty_outcome.prompt_tokens     = 5;
        empty_outcome.completion_tokens = 0;
        empty_outcome.finish_reason     = FinishReason::OutputLimit;
        serve::OpenAIChatStream s_empty(cid, /*include_usage=*/false, false, false, true);
        (void)s_empty.start();
        const auto empty_evs = s_empty.finish(empty_outcome);
        const auto empty_j   = parse_sse_json(empty_evs[0]);
        require(empty_j["choices"][0]["token_ids"] == nlohmann::json::array(),
                "empty stream must emit token_ids: []");
    }

    // Responses API minimal effort parity with chat_template.cpp (maps to Low, thinking enabled).
    const Json min_req = Json::parse(R"({
        "model": "qwen4-35b-a3b",
        "reasoning": {"effort": "minimal"},
        "input": "hi"
    })");
    auto parsed_min = serve::parse_responses_request(min_req, limits);
    require(parsed_min.generation.reasoning_effort == ReasoningEffort::Low &&
                parsed_min.generation.enable_thinking == true,
            "responses effort=minimal must align with chat_template (Low, thinking=true)");

    // Help text parity for --max-request-mib default (256 MiB).
    const std::string usage = serve::serve_usage_text("qwengine-serve");
    require(usage.find("--max-request-mib N       request body limit (default 256)") !=
                std::string::npos,
            "serve_usage_text --max-request-mib default must be 256");

    // SHA-256 file helper check against FIPS 180-4 test vectors.
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "qwengine_sha256_unit_test";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
        const fs::path empty_f = dir / "empty.bin";
        { std::ofstream out(empty_f, std::ios::binary); }
        require(serve::compute_file_sha256_hex(empty_f) ==
                    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "sha256 empty vector mismatch");
        const fs::path abc_f = dir / "abc.bin";
        {
            std::ofstream out(abc_f, std::ios::binary);
            out.write("abc", 3);
        }
        require(serve::compute_file_sha256_hex(abc_f) ==
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                "sha256 abc vector mismatch");
        require(serve::compute_file_sha256_hex(dir).empty(),
                "compute_file_sha256_hex on a directory must return empty string");
        require(serve::compute_overlay_sha256_hex(dir).empty(),
                "compute_overlay_sha256_hex on dir without overlay.safetensors must return empty");
        const fs::path ov_f = dir / "overlay.safetensors";
        {
            std::ofstream out(ov_f, std::ios::binary);
            out.write("abc", 3);
        }
        require(serve::compute_overlay_sha256_hex(ov_f) ==
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                "compute_overlay_sha256_hex direct file mismatch");
        require(serve::compute_overlay_sha256_hex(dir) ==
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                "compute_overlay_sha256_hex directory overlay.safetensors resolution mismatch");
        fs::remove_all(dir, ec);
    }

    std::cout << "  chat extensions (moe_topk / entropy / fork_state / harvest / sha256) ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_reasoning_effort_and_cli();
    test_safetensors_overlay();
    test_speculation_controller();
    test_qwen4_frontend_if_present();
    test_openai_responses_protocol();
    test_chat_extensions();
    std::cout << "PASS\n";
    return 0;
}
