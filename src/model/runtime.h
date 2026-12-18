#pragma once

// ModelRuntime owns everything one loaded Qwen4-35B-A3B model needs: GPU-resident weights (FP8
// dense + NVFP4 routed experts + optional MTP), mmap/RAM FP8 PLE n-gram table, per-sequence
// state, workspace, and the Forward composer. It runs eager prefill chunks; decode/verify graphs
// are built on top of it by StepRunner (model/step_graph.h).
#include "core/arena.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/linear/linear.h"
#include "kernels/qsa/qsa.h"
#include "model/config.h"
#include "model/dflash_weights.h"
#include "model/expert_offload.h"
#include "model/forward.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "model/vision_runner.h"
#include "model/vision_weights.h"
#include "model/weights.h"
#include "model/workspace.h"
#include "qwengine/types.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwengine::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    std::filesystem::path overlay_path;
    int32_t max_context              = 131072;
    int32_t prefill_chunk            = 4096;
    kernels::QsaKvFormat kv          = kernels::QsaKvFormat::K8V8;
    bool kv_host                     = false;
    int32_t kv_vram_tokens           = 0;
    bool dense_bf16                  = false;
    int32_t dense_bf16_from          = 999;
    kernels::Fp8LinearPath fp8_path  = kernels::Fp8LinearPath::Auto;
    bool mtp                         = true;
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head       = true;
    std::filesystem::path loop_dir;
    int32_t loop_depth               = 0;  // 0 = adapter default, 1 = disabled, 2..3 = loop passes
    std::optional<float> loop_cd_omega;
    std::optional<bool> loop_cd_ref_first;
    int32_t logit_rows               = 16;
    int read_threads                 = 8;
    // Hybrid VRAM/RAM MoE offload controls (-1 = auto from VRAM budget).
    int32_t gpu_moe_layers           = -1;
    int32_t expert_cache_mb          = -1;
    MoeOffloadMode moe_offload       = MoeOffloadMode::Auto;
    int32_t cpu_threads              = 0;
    MoeRoutingConfig moe_routing{};
    // Set by diagnostic ablation tools to keep X_mtp scratch even when MTP is disabled.
    bool reserve_ablation_ws         = false;
};

struct PrefillHooks {
    // Called (after a stream sync) once the embedding (layer = -1) and each main layer finished
    // for the chunk at rows [0, T) = positions [pos0, pos0 + T).
    std::function<void(int32_t layer, int32_t pos0, int32_t T)> after_layer;
    // When set, logits are computed for every position of the chunk in slices of logit_rows and
    // passed as device FP32 [rows][248320] (valid until the callback returns).
    std::function<void(int32_t pos0, int32_t rows, const float* logits)> on_logits;
    // Called after every completed chunk with the new position (e.g. to take session snapshots).
    std::function<void(int32_t position)> after_chunk;
    // Optional early stop layer (inclusive, e.g. 11 to capture post-Prelude loop anchors without
    // running layers 12..39, logits, MTP, or DFlash2). -1 disables early stop.
    int32_t stop_after_layer = -1;
    bool fine_snapshots      = false;
};

// Optional multimodal prefill side-channel (3D MRoPE coordinates + pre-encoded BF16 visual embeddings).
struct PrefillMultimodal {
    // Full-prompt 3D MRoPE coordinates indexed by absolute prompt position [0, prompt_len).
    // Leave empty for standard 1D text prefill (which uses position + runtime.rope_delta()).
    std::span<const int32_t> mrope_t;
    std::span<const int32_t> mrope_h;
    std::span<const int32_t> mrope_w;
    // Pre-encoded visual embeddings (host BF16 [vision_token_positions.size() * 2048]) and their
    // strictly increasing absolute prompt token positions.
    std::span<const uint16_t> vision_embeds_bf16;
    std::span<const int32_t> vision_token_positions;
};

class ModelRuntime {
public:
    explicit ModelRuntime(const RuntimeOptions& options);
    ~ModelRuntime();
    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const MoeRoutingConfig& moe_routing() const noexcept { return moe_routing_; }
    void set_moe_routing(const MoeRoutingConfig& cfg);
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ModelWeights& mutable_weights() noexcept { return weights_; }
    [[nodiscard]] const DFlashWeights& dflash_weights() const noexcept { return dflash_weights_; }
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_weights_.loaded(); }
    [[nodiscard]] const LoopWeights& loop_weights() const noexcept { return loop_weights_; }
    [[nodiscard]] bool has_loop() const noexcept { return loop_weights_.loaded(); }
    [[nodiscard]] bool has_vision() const noexcept { return vision_weights_.loaded(); }
    [[nodiscard]] std::size_t vision_host_bytes() const noexcept { return vision_weights_.host_bytes(); }
    [[nodiscard]] std::vector<uint16_t> encode_vision(const uint16_t* patches_bf16,
                                                      std::span<const VisionGridThw> grids);
    [[nodiscard]] ModelState& state() noexcept { return *state_; }
    [[nodiscard]] const ModelState& state() const noexcept { return *state_; }
    [[nodiscard]] Workspace& ws() noexcept { return workspace_->get(); }
    [[nodiscard]] const WorkspaceBuffer& workspace_buffer() const noexcept { return *workspace_; }
    [[nodiscard]] Forward& forward() noexcept { return *forward_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] io::PleStore& ple_store() noexcept { return *ple_store_; }
    [[nodiscard]] const io::PleStore& ple_store() const noexcept { return *ple_store_; }
    [[nodiscard]] bool ple_in_vram() const noexcept { return ple_vram_.p != nullptr; }
    [[nodiscard]] std::size_t ple_vram_bytes() const noexcept { return ple_vram_.bytes; }
    [[nodiscard]] const ExpertOffloadManager* expert_offload() const noexcept {
        return expert_offload_.get();
    }
    [[nodiscard]] std::size_t expert_cache_vram_bytes() const noexcept {
        return expert_offload_ ? static_cast<std::size_t>(expert_offload_->vram_bytes()) : 0;
    }
    [[nodiscard]] uint8_t* ple_staging_host() const noexcept {
        return static_cast<uint8_t*>(ple_buf_.data());
    }
    [[nodiscard]] const uint8_t* ple_staging_device() const noexcept {
        return static_cast<const uint8_t*>(ple_buf_.device_ptr());
    }
    [[nodiscard]] std::size_t host_pinned_bytes() const noexcept {
        return ple_buf_.size() + (input_staging_ ? input_staging_->size() : 0);
    }

    // New sequence: zero all state, position 0, n-gram history at sequence start.
    void reset_sequence();
    [[nodiscard]] int32_t position() const noexcept { return position_; }
    [[nodiscard]] int32_t rope_delta() const noexcept { return rope_delta_; }
    [[nodiscard]] const io::NgramHistory& ngram_history() const noexcept { return history_; }

    // Eager prefill of `tokens` at the current position (chunks of prefill_chunk). When MTP is
    // enabled, the MTP layer runs over every prompt position whose next token is known.
    void prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks = nullptr,
                 std::optional<int32_t> next_token = std::nullopt,
                 const PrefillMultimodal* mm       = nullptr);
    [[nodiscard]] int32_t last_rows() const noexcept { return last_rows_; }
    void clear_last_rows() noexcept { last_rows_ = 0; }

    // Next nonzero step sequence number (used by draft RNG).
    uint32_t next_seq();

    // Advance position/history after tokens were committed by a decode/verify step.
    void commit(std::span<const int32_t> tokens);

    // DFlash2 per-sequence recently-used out-of-draft-vocab token supplement (<= 512 ids).
    void reset_dflash_supplement(std::span<const int32_t> seed_tokens = {});
    void note_dflash_tokens(std::span<const int32_t> tokens);
    void sync_dflash_supplement(cudaStream_t s);

    // Session snapshots (GDN recurrent + conv, PLE conv, indexer raw-key rings).
    [[nodiscard]] std::size_t snapshot_bytes() const;
    void snapshot_to(void* host) const;
    void restore_from(const void* host, int32_t position, const io::NgramHistory& history,
                      int32_t rope_delta = 0);

    // Fast GPU-resident non-position state snapshot/restore (~0.08 ms D2D on A100) plus optional
    // final-hidden-state (32 KiB) and QSA KV prefix helpers for zero-prefill fork_state().
    void snapshot_to_device(void* dev) const;
    void restore_from_device(const void* dev, int32_t position, const io::NgramHistory& history,
                             int32_t rope_delta = 0);
    [[nodiscard]] static constexpr std::size_t last_hidden_bytes() noexcept {
        return sizeof(float) * std::size_t(dims::kStreamHidden);
    }
    [[nodiscard]] bool save_last_hidden_to(void* dst, bool dst_on_device) const;
    void restore_last_hidden_from(const void* src, bool src_on_device);
    [[nodiscard]] std::size_t position_prefix_bytes(int32_t position) const;
    void snapshot_position_prefix_to(void* dst, int32_t position, bool dst_on_device) const;
    void restore_position_prefix_from(const void* src, int32_t position, bool src_on_device);
    void prefill_mtp_single_from_x_last(int32_t pos, int32_t next_token);

    [[nodiscard]] std::string summary() const;

private:
    void prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                       const PrefillHooks* hooks, const PrefillMultimodal* mm);

    RuntimeOptions options_;
    MoeRoutingConfig moe_routing_{};
    ModelConfig config_;
    cudaStream_t stream_     = nullptr;
    cudaStream_t bg_stream_  = nullptr;  // lowest priority; verify GDN/PLE folds
    cudaStream_t aux_stream_ = nullptr;  // short parallel branches inside a layer
    ModelWeights weights_;
    VisionWeights vision_weights_;
    DFlashWeights dflash_weights_;
    LoopWeights loop_weights_;
    std::unique_ptr<io::PleStore> ple_store_;
    DeviceBuffer ple_vram_;
    kernels::PleDeviceTable ple_device_table_{};
    std::unique_ptr<ModelState> state_;
    std::unique_ptr<WorkspaceBuffer> workspace_;
    std::unique_ptr<kernels::CublasLtContext> cublas_;
    std::unique_ptr<VisionRunner> vision_runner_;
    std::unique_ptr<ExpertOffloadManager> expert_offload_;
    MappedHostBuffer ple_buf_;
    std::unique_ptr<PinnedHostBuffer> input_staging_;
    std::unique_ptr<Forward> forward_;
    io::NgramHistory history_{};
    int32_t position_      = 0;
    int32_t rope_delta_    = 0;
    int32_t max_mrope_pos_ = -1;
    int32_t last_rows_     = 0;
    uint32_t seq_          = 0;

    // Host tracking for DFlash2 per-sequence supplement (only active when draft_head is built).
    std::vector<uint8_t> dflash_in_draft_vocab_;
    std::vector<uint32_t> dflash_supp_stamp_;
    uint32_t dflash_supp_epoch_ = 1;
    std::array<int32_t, kernels::kDflashMaxSupplement> dflash_supp_ids_{};
    int32_t dflash_supp_count_     = 0;
    int32_t dflash_supp_write_pos_ = 0;
    bool dflash_supp_dirty_        = true;
    std::unique_ptr<PinnedHostBuffer> dflash_supp_stage_;
};

}  // namespace qwengine::model
