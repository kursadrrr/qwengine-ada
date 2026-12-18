#include "model/workspace.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <algorithm>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// Bump carver: with base == nullptr it only measures.
struct Carver {
  unsigned char* base = nullptr;
  std::size_t off = 0;
  template <class T>
  T* take(std::size_t count) {
    const std::size_t at = off;
    off = align_up(off + count * sizeof(T));
    return base ? reinterpret_cast<T*>(base + at) : nullptr;
  }
  void* bytes(std::size_t n) { return take<unsigned char>(n); }
};

using kernels::LinearEpilogue;

struct LinearShape {
  int32_t n, k;
  LinearEpilogue ep;
  int32_t rows;  // tokens the projection runs over
};

std::size_t linear_ws_bytes(const WorkspaceOptions& o) {
  const int32_t T = o.max_tokens;
  const LinearShape fp8[] = {
      {12288, 2048, LinearEpilogue::StoreBf16, T},  {9216, 2048, LinearEpilogue::StoreBf16, T},
      {2048, 4096, LinearEpilogue::GrWrite, T},      {1024, 2048, LinearEpilogue::SwiGlu, T},
      {2048, 512, LinearEpilogue::SharedScale, T},   {256, 8192, LinearEpilogue::SiluQuarter, T},
      {8192, 256, LinearEpilogue::GrMix, T},         {8192, 2048, LinearEpilogue::StoreBf16, T},
      {248320, 2048, LinearEpilogue::StoreF32, o.logit_rows},
  };
  const LinearShape bf16_always[] = {
      {257, 2048, LinearEpilogue::StoreF32, T},
      {64, 2048, LinearEpilogue::StoreF32, T},
      {640, 2048, LinearEpilogue::StoreBf16, T},
  };
  std::size_t best = 0;
  for (const auto& s : fp8) {
    best = std::max(best, kernels::linear_fp8_workspace_bytes(s.n, s.k, s.rows));
    if (o.dense_bf16) best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
  }
  if (o.has_mtp) {
    best = std::max(best, kernels::linear_fp8_workspace_bytes(2048, 2048, 4 * T));
    if (o.dense_bf16) {
      best = std::max(best, kernels::linear_bf16_workspace_bytes(
                                2048, 2048, LinearEpilogue::StoreBf16, 4 * T));
    }
  }
  for (const auto& s : bf16_always)
    best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
  if (o.has_dflash) {
    const int32_t df_ctx = std::min(T, kernels::kDflashRingCapacity);
    const LinearShape df_fp8[] = {
        {2048, 10240, LinearEpilogue::StoreBf16, df_ctx},
        {512, 2048, LinearEpilogue::StoreBf16, df_ctx},
        {2560, 2048, LinearEpilogue::StoreBf16, kernels::kDflashBlockSize},
        {12288, 2048, LinearEpilogue::SwiGlu, kernels::kDflashBlockSize},
        {2048, 6144, LinearEpilogue::StoreBf16, kernels::kDflashBlockSize},
    };
    for (const auto& s : df_fp8) {
      best = std::max(best, kernels::linear_fp8_workspace_bytes(s.n, s.k, s.rows));
      if (o.dense_bf16) best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
    }
    best = std::max(best, kernels::linear_bf16_workspace_bytes(
                              256, 2048, LinearEpilogue::StoreF32, kernels::kDflashDraftSlots));
  }
  if (o.has_loop) {
    const int32_t r = std::max<int32_t>(16, o.loop_rank);
    const LinearShape loop_bf16[] = {
        {r, 2 * dims::kStreamHidden, LinearEpilogue::StoreBf16, T},
        {dims::kStreamHidden, r, LinearEpilogue::StoreBf16, T},
        {r, dims::kStreamHidden, LinearEpilogue::StoreBf16, T},
    };
    for (const auto& s : loop_bf16) {
      best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
    }
  }
  return best;
}

Workspace carve(const WorkspaceOptions& o, unsigned char* base, std::size_t* total) {
  if (o.max_tokens < dims::kMaxStepTokens) throw std::invalid_argument("workspace max_tokens < 16");
  if (o.logit_rows < dims::kMaxStepTokens) throw std::invalid_argument("workspace logit_rows < 16");
  const std::size_t T = std::size_t(o.max_tokens);
  Carver c{base};
  Workspace w;
  w.options = o;
  w.tokens = c.take<int32_t>(T + 1);
  w.positions = c.take<int32_t>(T);
  w.mrope_positions = c.take<int32_t>(3 * T);
  w.rope_delta = c.take<int32_t>(4);
  w.seq = c.take<uint32_t>(4);

  w.X = c.take<float>(T * dims::kStreamHidden);
  w.Xn = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  w.inj = c.take<float>(T * dims::kStreams);
  w.r = c.take<__nv_bfloat16>(T * dims::kGrLowRankPadded);
  w.mix = c.take<__nv_bfloat16>(T * dims::kHidden);
  w.emb = c.take<__nv_bfloat16>(T * dims::kHidden);

  // Mutually exclusive per-stage scratch (GDN, QSA, MoE prefill, PLE, MTP pre-QSA, Loop) never
  // execute concurrently, so they share a single phase-aliased region (~730 MiB saved at T=4096).
  const std::size_t stage_base = c.off;
  std::size_t stage_end        = stage_base;

  // Stage 1: GDN mixer + WY chunked prefill workspace.
  c.off        = stage_base;
  w.qkvz       = c.take<__nv_bfloat16>(T * dims::kGdnQkvzRows);
  w.ab         = c.take<float>(T * 2 * dims::kGdnValueHeads);
  w.conv_out   = c.take<__nv_bfloat16>(T * dims::kGdnConvChannels);
  w.g          = c.take<float>(T * dims::kGdnValueHeads);
  w.beta       = c.take<float>(T * dims::kGdnValueHeads);
  w.core       = c.take<__nv_bfloat16>(T * dims::kGdnValueDim);
  w.normed     = c.take<__nv_bfloat16>(T * dims::kGdnValueDim);
  w.gdn_ws_bytes = kernels::gdn_prefill_workspace_bytes(o.max_tokens);
  w.gdn_ws     = w.gdn_ws_bytes ? c.bytes(w.gdn_ws_bytes) : nullptr;
  stage_end    = std::max(stage_end, c.off);

  // Stage 2: QSA mixer + indexer score + split-K attention workspace.
  // indexer_score_topk (writes selected/counts, uses score_ws) always completes before
  // qsa_attention (reads selected/counts, uses attn_ws), so selected/counts/attn stay strictly
  // outside the aliased [score_ws | attn_ws] scratch region (0 B extra VRAM at 1M ctx).
  c.off          = stage_base;
  w.qkv          = c.take<__nv_bfloat16>(T * dims::kQsaQkvRows);
  w.q            = c.take<__nv_bfloat16>(T * dims::kQsaAttnOut);
  w.k            = c.take<__nv_bfloat16>(T * dims::kQsaKvHeads * dims::kQsaHeadDim);
  w.idx          = c.take<__nv_bfloat16>(T * dims::kIndexerRows);
  w.q_idx        = c.take<__nv_bfloat16>(T * dims::kIndexerHeads * dims::kIndexerHeadDim);
  w.selected     = c.take<int32_t>(T * dims::kIndexerTopBlocks);
  w.counts       = c.take<int32_t>(T);
  w.attn         = c.take<__nv_bfloat16>(T * dims::kQsaAttnOut);
  const std::size_t qsa_scratch_base = c.off;
  w.score_ws_bytes = kernels::indexer_score_workspace_bytes(o.max_tokens, o.max_blocks);
  w.score_ws     = w.score_ws_bytes ? c.bytes(w.score_ws_bytes) : nullptr;
  const std::size_t score_end = c.off;
  c.off          = qsa_scratch_base;
  w.attn_ws_bytes = kernels::qsa_attention_workspace_bytes(o.max_tokens);
  w.attn_ws      = w.attn_ws_bytes ? c.bytes(w.attn_ws_bytes) : nullptr;
  c.off          = std::max(score_end, c.off);
  stage_end      = std::max(stage_end, c.off);

  // Stage 3: MoE routing, shared expert, and mutually exclusive prefill / decode workspaces.
  // moe_prefill (GPU prefill or offload T > 96) and moe_decode (decode/verify/offload T <= 96)
  // never execute concurrently; aliasing moe_decode (sized for kMaxTopK=16 = 132,096 B) over
  // moe_prefill (>= 335 KiB even at T=8) guarantees 0 B extra permanent VRAM and zero OOB under
  // dynamic per-request moe_topk overrides up to 16.
  c.off      = stage_base;
  w.router   = c.take<float>(T * dims::kRouterRows);
  w.shared_h = c.take<__nv_bfloat16>(T * dims::kSharedInter);
  w.y_shared = c.take<float>(T * dims::kHidden);
  const std::size_t moe_scratch_base = c.off;
  {
    void* p = c.bytes(kernels::moe_prefill_workspace_bytes(o.max_tokens, o.moe_max_topk));
    if (base) w.moe_prefill = kernels::make_moe_prefill_workspace(p, o.max_tokens, o.moe_max_topk);
  }
  const std::size_t moe_prefill_end = c.off;
  c.off = moe_scratch_base;
  {
    void* p = c.bytes(kernels::moe_decode_workspace_bytes(dims::kMaxTopK));
    if (base) w.moe_decode = kernels::make_moe_decode_workspace(p, dims::kMaxTopK);
  }
  c.off = std::max(moe_prefill_end, c.off);
  stage_end = std::max(stage_end, c.off);

  // Stage 4: PLE (runs once before layer 1; prefill folds c_record_prefill inline before returning).
  c.off              = stage_base;
  w.E                = c.take<__nv_bfloat16>(T * dims::kHidden);
  w.K                = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  w.V                = c.take<__nv_bfloat16>(T * dims::kHidden);
  w.c_record_prefill = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  w.ple_ws_bytes     = kernels::ple_mix_workspace_bytes(o.max_tokens);
  w.ple_ws           = w.ple_ws_bytes ? c.bytes(w.ple_ws_bytes) : nullptr;
  stage_end          = std::max(stage_end, c.off);

  // Stage 5: MTP pre-QSA fusion scratch (dead once mtp_merge_streams writes X_mtp).
  if (o.has_mtp) {
    c.off   = stage_base;
    w.hid_n = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
    w.h     = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
    w.e     = c.take<__nv_bfloat16>(T * dims::kHidden);
    w.emb_n = c.take<__nv_bfloat16>(T * dims::kHidden);
    stage_end = std::max(stage_end, c.off);
  }

  // Stage 6: Recurrent-depth loop bridge scratch.
  if (o.has_loop) {
    c.off        = stage_base;
    w.loop_cat   = c.take<__nv_bfloat16>(T * 2 * dims::kStreamHidden);
    w.loop_mid   = c.take<__nv_bfloat16>(T * std::size_t(std::max<int32_t>(16, o.loop_rank)));
    w.loop_delta = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
    stage_end    = std::max(stage_end, c.off);
  }
  c.off = stage_end;
  w.stage_scratch = base ? (base + stage_base) : nullptr;
  w.stage_scratch_bytes = stage_end - stage_base;

  // Persistent small decode/verify buffers that outlive individual stages.
  w.c_record = c.take<__nv_bfloat16>(std::size_t(dims::kMaxStepTokens) * dims::kStreamHidden);

  if (o.has_mtp) {
    w.X_mtp = c.take<float>(T * dims::kStreamHidden);
  }

  w.logits = c.take<float>(std::size_t(o.logit_rows) * dims::kVocab);

  if (o.has_dflash) {
    const int32_t df_ctx = std::min(o.max_tokens, kernels::kDflashRingCapacity);
    w.dflash_max_ctx_rows = df_ctx;
    w.dflash_feat =
        c.take<__nv_bfloat16>(std::size_t(df_ctx) * kernels::kDflashNumTaps * kernels::kDflashHidden);
    w.dflash_ctx = c.take<__nv_bfloat16>(std::size_t(df_ctx) * kernels::kDflashHidden);
    w.dflash_ctx_kv = c.take<__nv_bfloat16>(std::size_t(df_ctx) * 2 * kernels::kDflashKvDim);
    constexpr std::size_t B = kernels::kDflashBlockSize;
    constexpr std::size_t S = kernels::kDflashDraftSlots;
    w.dflash_x = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_n = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_conv_proj = c.take<__nv_bfloat16>(B * 512);
    w.dflash_conv_in = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_qkv =
        c.take<__nv_bfloat16>(B * (kernels::kDflashHidden + 2 * kernels::kDflashKvDim));
    w.dflash_q = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_k = c.take<__nv_bfloat16>(B * kernels::kDflashKvDim);
    w.dflash_v = c.take<__nv_bfloat16>(B * kernels::kDflashKvDim);
    w.dflash_attn_out = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_sub_out = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_mlp_h = c.take<__nv_bfloat16>(B * 6144);
    w.dflash_attn_ws =
        static_cast<float*>(c.bytes(kernels::dflash_attn_workspace_bytes()));
    w.dflash_topk_ws =
        static_cast<unsigned long long*>(c.bytes(kernels::dflash_topk_workspace_bytes()));
    w.dflash_topk_vals = c.take<float>(S * kernels::kDflashSelectorTopK);
    w.dflash_topk_ids = c.take<int32_t>(S * kernels::kDflashSelectorTopK);
    w.dflash_g = c.take<float>(S * kernels::kDflashSelectorRank);
    w.dflash_frontier = c.take<int32_t>(4);
    w.dflash_supp_ids = c.take<int32_t>(kernels::kDflashMaxSupplement);
    w.dflash_supp_count = c.take<int32_t>(4);
    w.dflash_supp_logits = c.take<float>(S * kernels::kDflashMaxSupplement);
  }

  if (o.has_loop) {
    w.loop_anchor = c.take<float>(T * dims::kStreamHidden);
    w.loop_s_prev = c.take<float>(T * dims::kStreamHidden);
    w.loop_s_ref = c.take<float>(T * dims::kStreamHidden);
  }

  w.linear_ws_bytes = linear_ws_bytes(o);
  w.linear_ws = w.linear_ws_bytes ? c.bytes(w.linear_ws_bytes) : nullptr;
  w.sample_ws_bytes = kernels::sampling_workspace_bytes(dims::kVocab, dims::kMaxStepTokens);
  w.sample_ws = w.sample_ws_bytes ? c.bytes(w.sample_ws_bytes) : nullptr;
  w.accept_ws_bytes = kernels::speculative_accept_workspace_bytes(dims::kVocab, dims::kMaxStepTokens - 1);
  w.accept_ws = w.accept_ws_bytes ? c.bytes(w.accept_ws_bytes) : nullptr;

  *total = c.off;
  return w;
}

}  // namespace

std::size_t WorkspaceBuffer::device_bytes(const WorkspaceOptions& options) {
  std::size_t total = 0;
  carve(options, nullptr, &total);
  return total;
}

Workspace WorkspaceBuffer::view(const WorkspaceOptions& options, void* memory, std::size_t bytes) {
  if (!memory || bytes < device_bytes(options)) throw std::invalid_argument("workspace loan too small");
  std::size_t total = 0;
  return carve(options, static_cast<unsigned char*>(memory), &total);
}

void WorkspaceBuffer::initialize(const Workspace& w, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(w.r, 0, std::size_t(w.options.max_tokens) *
                            dims::kGrLowRankPadded * sizeof(__nv_bfloat16), stream));
}

WorkspaceBuffer::WorkspaceBuffer(const WorkspaceOptions& options) {
  std::size_t total = 0;
  carve(options, nullptr, &total);
  buffer_ = DeviceBuffer(total);
  // Zero once: the padded GR low-rank columns (320..383) must stay zero forever.
  buffer_.fill(0);
  ws_ = carve(options, static_cast<unsigned char*>(buffer_.p), &total);
}

}  // namespace qwengine::model
