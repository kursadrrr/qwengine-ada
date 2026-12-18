// Number parsing adapted from cinference:src/serve/serve_options.cpp @ 383e5db. See NOTICE.
#include "serve/cli_common.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace qwengine::serve {

LogLevel parse_log_level(std::string_view value) {
    if (value == "trace") return LogLevel::Trace;
    if (value == "debug") return LogLevel::Debug;
    if (value == "info") return LogLevel::Info;
    if (value == "warning" || value == "warn") return LogLevel::Warning;
    if (value == "error") return LogLevel::Error;
    if (value == "critical") return LogLevel::Critical;
    if (value == "off") return LogLevel::Off;
    throw std::invalid_argument("invalid log level: " + std::string(value));
}

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    errno            = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

KvCacheStorage parse_kv_storage(std::string_view value) {
    if (value == "k8v8") return KvCacheStorage::K8V8;
    if (value == "k8v4") return KvCacheStorage::K8V4;
    if (value == "bf16") return KvCacheStorage::BF16;
    throw std::invalid_argument("invalid --kv (expected k8v8|k8v4|bf16): " + std::string(value));
}

SpeculativeBackend parse_spec_backend(std::string_view value) {
    if (value == "auto") return SpeculativeBackend::Auto;
    if (value == "mtp") return SpeculativeBackend::Mtp;
    if (value == "dflash") return SpeculativeBackend::DFlash;
    if (value == "lookup") return SpeculativeBackend::Lookup;
    if (value == "none") return SpeculativeBackend::None;
    throw std::invalid_argument("invalid --spec (expected auto|mtp|dflash|lookup|none): " +
                                std::string(value));
}

MoeOffloadMode parse_moe_offload(std::string_view value) {
    if (value == "auto") return MoeOffloadMode::Auto;
    if (value == "cache" || value == "pcie") return MoeOffloadMode::Cache;
    if (value == "cpu") return MoeOffloadMode::Cpu;
    if (value == "hybrid") return MoeOffloadMode::Hybrid;
    throw std::invalid_argument("invalid --moe-offload (expected auto|cache|cpu|hybrid): " +
                                std::string(value));
}

bool parse_dense_bf16(std::string_view value) {
    if (value == "fp8") return false;
    if (value == "bf16") return true;
    throw std::invalid_argument("invalid --dense (expected fp8|bf16): " + std::string(value));
}

namespace {

std::uint32_t parse_u32(const char* text, const char* label) {
    return static_cast<std::uint32_t>(parse_nonnegative_int(text, label));
}

} // namespace

bool parse_engine_flag(std::string_view arg, const RequireValue& value, EngineOptions& options) {
    if (arg == "--model-dir" || arg == "--pack") {
        options.model_dir = value(arg == "--pack" ? "--pack" : "--model-dir");
    } else if (arg == "--overlay") {
        options.overlay_path = value("--overlay");
    } else if (arg == "--dflash-dir") {
        options.dflash_dir = value("--dflash-dir");
    } else if (arg == "--dflash-draft-head") {
        options.dflash_use_draft_head = true;
    } else if (arg == "--dflash-full-head") {
        options.dflash_use_draft_head = false;
    } else if (arg == "--loop" || arg == "--loop-dir") {
        options.loop_dir = value(arg == "--loop" ? "--loop" : "--loop-dir");
    } else if (arg == "--loop-depth") {
        const int depth = parse_nonnegative_int(value("--loop-depth"), "loop-depth");
        if (depth < 1 || depth > 8) throw std::invalid_argument("--loop-depth must be in [1,8]");
        options.loop_depth = depth;
    } else if (arg == "--loop-cd-omega" || arg == "--loopcd-omega") {
        options.loop_cd_omega = parse_float_in(
            value(arg == "--loop-cd-omega" ? "--loop-cd-omega" : "--loopcd-omega"),
            "loop-cd-omega", 0.0F, 2.0F);
    } else if (arg == "--loop-cd-ref" || arg == "--loopcd-ref") {
        const std::string_view ref = value(arg == "--loop-cd-ref" ? "--loop-cd-ref" : "--loopcd-ref");
        if (ref == "first") options.loop_cd_ref_first = true;
        else if (ref == "prev") options.loop_cd_ref_first = false;
        else throw std::invalid_argument("invalid --loop-cd-ref (expected first|prev): " +
                                         std::string(ref));
    } else if (arg == "--ctx") {
        options.max_context = parse_u32(value("--ctx"), "ctx");
    } else if (arg == "--prefill-chunk") {
        options.prefill_chunk = parse_u32(value("--prefill-chunk"), "prefill-chunk");
    } else if (arg == "--spec") {
        options.speculative.backend = parse_spec_backend(value("--spec"));
    } else if (arg == "--kv") {
        options.kv_cache = parse_kv_storage(value("--kv"));
    } else if (arg == "--dense") {
        options.dense_bf16 = parse_dense_bf16(value("--dense"));
    } else if (arg == "--dense-bf16-from") {
        const int n = parse_nonnegative_int(value("--dense-bf16-from"), "dense-bf16-from");
        if (n > 40) throw std::invalid_argument("--dense-bf16-from must be in [0,40]");
        options.dense_bf16_from = n;
    } else if (arg == "--kv-host") {
        options.kv_host = true;
    } else if (arg == "--kv-vram-tokens") {
        options.kv_vram_tokens = parse_u32(value("--kv-vram-tokens"), "kv-vram-tokens");
    } else if (arg == "--no-cuda-graph") {
        options.use_cuda_graph = false;
    } else if (arg == "--gpu-moe-layers") {
        const char* v = value("--gpu-moe-layers");
        if (std::string_view(v) == "auto") {
            options.gpu_moe_layers = -1;
        } else {
            const int n = parse_nonnegative_int(v, "gpu-moe-layers");
            if (n > 40) throw std::invalid_argument("--gpu-moe-layers must be in [0,40] or auto");
            options.gpu_moe_layers = n;
        }
    } else if (arg == "--expert-cache-mb") {
        const char* v = value("--expert-cache-mb");
        if (std::string_view(v) == "auto") {
            options.expert_cache_mb = -1;
        } else {
            const int mb = parse_nonnegative_int(v, "expert-cache-mb");
            if (mb > 32768) throw std::invalid_argument("--expert-cache-mb must be in [0,32768] or auto");
            options.expert_cache_mb = mb;
        }
    } else if (arg == "--moe-offload") {
        options.moe_offload = parse_moe_offload(value("--moe-offload"));
    } else if (arg == "--moe-topk") {
        const int k = parse_nonnegative_int(value("--moe-topk"), "moe-topk");
        if (k < 8 || k > 16) throw std::invalid_argument("--moe-topk must be in [8,16]");
        options.moe_routing.top_k = k;
    } else if (arg == "--moe-entropy-topk") {
        const char* v = value("--moe-entropy-topk");
        int base = 0, boost = 0;
        float thresh = -1.0f;
        char extra = '\0';
        if (std::sscanf(v, "%d,%d,%f%c", &base, &boost, &thresh, &extra) != 3 ||
            base < 1 || base > 16 || boost < base || boost > 16 || !(thresh >= 0.0f)) {
            throw std::invalid_argument(
                "invalid --moe-entropy-topk (expected BASE,BOOST,THRESH with 1<=BASE<=BOOST<=16, THRESH>=0): " +
                std::string(v));
        }
        options.moe_routing.entropy_base_k    = base;
        options.moe_routing.entropy_boost_k   = boost;
        options.moe_routing.entropy_threshold = thresh;
    } else if (arg == "--cpu-threads") {
        const int n = parse_nonnegative_int(value("--cpu-threads"), "cpu-threads");
        if (n > 64) throw std::invalid_argument("--cpu-threads must be in [0,64]");
        options.cpu_threads = n;
    } else if (arg == "--read-threads") {
        options.read_threads = parse_nonnegative_int(value("--read-threads"), "read-threads");
    } else if (arg == "--max-batch") {
        const int mb = parse_nonnegative_int(value("--max-batch"), "max-batch");
        if (mb < 1 || mb > 8) throw std::invalid_argument("--max-batch must be in [1,8]");
        options.max_batch = mb;
    } else if (arg == "--snapshots") {
        options.snapshots = parse_u32(value("--snapshots"), "snapshots");
    } else if (arg == "--device") {
        options.device = parse_nonnegative_int(value("--device"), "device");
    } else if (arg == "--chat-template") {
        options.chat_template_path = value("--chat-template");
    } else {
        return false;
    }
    return true;
}

bool parse_sampling_flag(std::string_view arg, const RequireValue& value,
                         SamplingOverrides& overrides) {
    if (arg == "--temperature") {
        overrides.temperature = parse_float_in(value("--temperature"), "temperature", 0.0F, 2.0F);
    } else if (arg == "--top-p") {
        overrides.top_p = parse_float_in(value("--top-p"), "top-p", 0.0F, 1.0F);
    } else if (arg == "--top-k") {
        const int top_k = parse_nonnegative_int(value("--top-k"), "top-k");
        if (top_k > 20) throw std::invalid_argument("top-k must be in [0,20]");
        overrides.top_k = top_k;
    } else if (arg == "--min-p") {
        overrides.min_p = parse_float_in(value("--min-p"), "min-p", 0.0F, 1.0F);
    } else if (arg == "--presence-penalty") {
        overrides.presence_penalty =
            parse_float_in(value("--presence-penalty"), "presence-penalty", -2.0F, 2.0F);
    } else if (arg == "--frequency-penalty") {
        overrides.frequency_penalty =
            parse_float_in(value("--frequency-penalty"), "frequency-penalty", -2.0F, 2.0F);
    } else if (arg == "--seed") {
        overrides.seed = parse_u64(value("--seed"), "seed");
    } else {
        return false;
    }
    return true;
}

void validate_engine_options(const EngineOptions& options) {
    if (options.model_dir.empty()) throw std::invalid_argument("--model-dir is required");
    if (options.max_context == 0) throw std::invalid_argument("--ctx must be positive");
    if (options.prefill_chunk == 0 || options.prefill_chunk % 8 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 8");
    }
    if (options.read_threads < 1 || options.read_threads > 64) {
        throw std::invalid_argument("--read-threads must be in [1,64]");
    }
    if (options.max_batch < 1 || options.max_batch > 8) {
        throw std::invalid_argument("--max-batch must be in [1,8]");
    }
    if (options.snapshots == 0) throw std::invalid_argument("--snapshots must be positive");
    if (options.moe_routing.top_k != 0 &&
        (options.moe_routing.top_k < 8 || options.moe_routing.top_k > 16)) {
        throw std::invalid_argument("--moe-topk must be in [8,16]");
    }
    if (options.moe_routing.entropy_threshold >= 0.0F) {
        if (options.moe_routing.entropy_base_k < 1 || options.moe_routing.entropy_base_k > 16 ||
            options.moe_routing.entropy_boost_k < options.moe_routing.entropy_base_k ||
            options.moe_routing.entropy_boost_k > 16) {
            throw std::invalid_argument("--moe-entropy-topk bounds invalid (expected 1<=BASE<=BOOST<=16)");
        }
    }
}

std::string engine_flags_usage() {
    return "  --model-dir PATH          Qwen4-35B-A3B-NVFP4 directory (required; alias --pack)\n"
           "  --overlay PATH            overlay .safetensors file (dense BF16 and/or NVFP4 expert overrides)\n"
           "  --dflash-dir PATH         DFlash2 draft checkpoint dir (replaces MTP when set)\n"
           "  --dflash-full-head        use full 248K lm_head for DFlash2 unary top-16 (default: 32K + 512 supplement)\n"
           "  --loop PATH               recurrent-depth loop adapter dir (e.g. Looped-Qwen4-35B-A3B; alias --loop-dir)\n"
           "  --loop-depth N            core loop passes (1=off, 2, 3; default: adapter default)\n"
           "  --loop-cd-omega F         LoopCD-Hidden extrapolation weight [0,2] (default: adapter default)\n"
           "  --loop-cd-ref first|prev  LoopCD-Hidden reference pass (default: adapter default)\n"
           "  --ctx N                   max context tokens (default 131072)\n"
           "  --prefill-chunk N         prefill chunk tokens, multiple of 8 (default 4096)\n"
           "  --spec auto|mtp|dflash|lookup|none  speculative decoding source (default auto)\n"
           "  --kv k8v8|k8v4|bf16       KV cache storage (default k8v8)\n"
           "  --dense fp8|bf16          dense weights (bf16 = validation mode; default fp8)\n"
           "  --dense-bf16-from N       store layers [N..39] + mixer + lm_head in pure BF16 (default off)\n"
           "  --kv-host                 store QSA KV planes in 2 MiB hugepage pinned host RAM (1M ctx)\n"
           "  --kv-vram-tokens N        hybrid tiered KV: keep 0..N-1 in VRAM and N..ctx-1 in host hugepages\n"
           "  --gpu-moe-layers N|auto   GPU-resident MoE layers [0..40] (default auto VRAM budget)\n"
           "  --expert-cache-mb N|auto  VRAM expert cache / prefill staging MiB (default auto)\n"
           "  --moe-offload auto|cache|cpu|hybrid  offload backend for RAM MoE layers (default auto)\n"
           "  --moe-topk N              active MoE experts per token [8..16] (default: model config)\n"
           "  --moe-entropy-topk B,K,T  entropy-gated adaptive top-K: BASE,BOOST,THRESH (default off)\n"
           "  --cpu-threads N           CPU MoE worker threads (0 = auto physical cores)\n"
           "  --no-cuda-graph           eager decode steps\n"
           "  --read-threads N          safetensors loader threads (default 8)\n"
           "  --max-batch N             concurrent batched decode slots [1..8] (default 1; >1 forces --spec none)\n"
           "  --snapshots N             session snapshot slots (default 6)\n"
           "  --device N                CUDA device (default 0)\n"
           "  --chat-template FILE      override <model-dir>/tokenizer-compat/chat_template.jinja\n";
}

std::string sampling_flags_usage() {
    return "  --temperature F [0,2]  --top-p F [0,1]  --top-k N [0,20]  --min-p F [0,1]\n"
           "  --presence-penalty F [-2,2]  --frequency-penalty F [-2,2]  --seed N\n";
}

} // namespace qwengine::serve
