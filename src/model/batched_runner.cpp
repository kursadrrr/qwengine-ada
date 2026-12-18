#include "model/batched_runner.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace qwengine::model {
namespace k = qwengine::kernels;

BatchedRunner::BatchedRunner(ModelRuntime& rt, std::int32_t max_batch, bool use_graphs)
    : rt_(rt),
      max_batch_(max_batch),
      use_graphs_(use_graphs),
      d_sample_cfgs_(std::size_t(max_batch) * sizeof(k::SamplingConfig)),
      d_tokens_(std::size_t(max_batch) * sizeof(std::int32_t)),
      d_positions_(std::size_t(max_batch) * sizeof(std::int32_t)),
      d_ple_hist_(std::size_t(max_batch) * 2 * sizeof(std::int32_t)),
      d_sampled_(std::size_t(max_batch) * sizeof(std::int32_t)),
      d_prefill_pos_(sizeof(std::int32_t)),
      h_tokens_(std::size_t(max_batch), 0),
      h_positions_(std::size_t(max_batch), 0),
      h_ple_hist_(std::size_t(max_batch) * 2, dims::kEosToken),
      h_sampled_(std::size_t(max_batch), 0) {
    if (max_batch_ < 1 || max_batch_ > dims::kMaxGraphWidth) {
        throw std::invalid_argument("BatchedRunner: max_batch must be in [1, 8]");
    }
    if (rt_.options().mtp || !rt_.options().dflash_dir.empty() || rt_.options().loop_depth > 1) {
        throw std::invalid_argument(
            "BatchedRunner: requires MTP=off, DFlash=off, and loop_depth<=1");
    }
    if (rt_.weights().has_offloaded_experts()) {
        throw std::invalid_argument("BatchedRunner: requires all 40 MoE layers GPU-resident");
    }

    StateOptions st_opt;
    st_opt.max_context    = rt_.options().max_context;
    st_opt.kv_format      = rt_.options().kv;
    st_opt.has_mtp        = false;
    st_opt.has_dflash     = false;
    st_opt.loop_passes    = 1;
    st_opt.kv_on_host     = rt_.options().kv_host;
    st_opt.kv_vram_tokens = rt_.options().kv_vram_tokens;

    slots_.reserve(std::size_t(max_batch_));
    token_counts_.reserve(std::size_t(max_batch_));
    for (std::int32_t b = 0; b < max_batch_; ++b) {
        slots_.push_back(std::make_unique<ModelState>(st_opt));
        token_counts_.emplace_back(std::size_t(dims::kVocab) * sizeof(std::int32_t));
    }

    stage_np_ = DeviceBuffer(slots_[0]->non_pos_snapshot_bytes());
    stage_kv_ = DeviceBuffer(slots_[0]->position_prefix_bytes(rt_.options().max_context));

    spdlog::info(
        "BatchedRunner ready: max_batch={} use_graphs={} slot_state={:.2f} MiB "
        "total_pool={:.2f} GiB prefix_cache_slots={}",
        max_batch_, use_graphs_ ? "yes" : "no",
        double(slots_[0]->bytes()) / (1024.0 * 1024.0),
        double(state_pool_bytes()) / (1024.0 * 1024.0 * 1024.0),
        kMaxPrefixCacheEntries);
}

std::size_t BatchedRunner::state_pool_bytes() const noexcept {
    std::size_t total = stage_np_.bytes + stage_kv_.bytes;
    for (const auto& s : slots_) total += s->bytes();
    for (const auto& tc : token_counts_) total += tc.bytes;
    for (const auto& e : prefix_cache_) {
        total += e.non_pos.bytes + e.pos_kv.bytes + e.first_logits.bytes;
    }
    return total;
}

void BatchedRunner::reset_graphs_and_cache() {
    graph_captured_ = false;
    full_graph_.reset();
    prefix_cache_.clear();
}

void BatchedRunner::run_forward_batched(const std::vector<ModelState*>& states,
                                        const std::int32_t* d_tokens,
                                        const std::int32_t* d_positions,
                                        const std::int32_t* d_ple_hist,
                                        std::int32_t B,
                                        cudaStream_t s) {
    Workspace& ws   = rt_.ws();
    Forward& fwd    = rt_.forward();
    const auto& wts = rt_.weights();

    auto dense_w = [&](const __nv_bfloat16* x, std::int32_t T, const Fp8Weight& w,
                       const k::LinearEpilogueParams& ep) {
        if (w.bf16 != nullptr) {
            k::linear_bf16(x, T, {w.bf16, w.n, w.k}, ep, fwd.context().cublas, ws.linear_ws,
                           ws.linear_ws_bytes, s);
        } else {
            const k::Fp8LinearPath path =
                w.n == dims::kVocab ? k::Fp8LinearPath::Auto : fwd.context().fp8_path;
            k::linear_fp8(x, T, {w.codes, w.scales, w.n, w.k}, ep, ws.linear_ws, ws.linear_ws_bytes,
                          s, path);
        }
    };
    auto dense_bf = [&](const __nv_bfloat16* x, std::int32_t T, const Bf16Weight& w,
                        const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, T, {w.data, w.n, w.k}, ep, fwd.context().cublas, ws.linear_ws,
                       ws.linear_ws_bytes, s);
    };

    k::embed_gather(wts.embedding().device, d_tokens, B, ws.X, nullptr, s);

    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        const LayerWeights& L = wts.layer(l);

        if (l == dims::kPleLayer) {
            const PleWeights& pw = wts.ple();
            if (fwd.context().ple_device_table.data != nullptr) {
                for (std::int32_t b = 0; b < B; ++b) {
                    k::ple_gather_dequant(fwd.context().ple_device_table, d_tokens + b, 1,
                                          d_ple_hist + b * 2, dims::kEosToken, dims::kEosToken,
                                          ws.E + std::size_t(b) * dims::kHidden, s);
                }
            } else {
                k::ple_dequant(rt_.ple_staging_device(), B, rt_.ple_store().weight_scale(), ws.E,
                               s);
            }
            dense_w(ws.E, B, pw.key, k::linear_store_bf16(ws.K));
            dense_w(ws.E, B, pw.value, k::linear_store_bf16(ws.V));
            const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data,
                                      pw.conv.data};
            for (std::int32_t b = 0; b < B; ++b) {
                k::ple_mix(ws.X + std::size_t(b) * dims::kStreamHidden,
                           ws.K + std::size_t(b) * 8192,
                           ws.V + std::size_t(b) * dims::kHidden,
                           mw, states[std::size_t(b)]->ple_conv_state(),
                           ws.c_record + std::size_t(b) * 8192, 1, /*commit_state=*/true,
                           ws.ple_ws, ws.ple_ws_bytes, s);
            }
        }

        if (L.attn_gr.down.bf16 == nullptr && fwd.context().fp8_path != k::Fp8LinearPath::A8 &&
            B <= k::kGrNormDownMaxTokens) {
            k::gr_norm_down(ws.X, B, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                            L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
        } else {
            k::gr_norm(ws.X, B, L.attn_gr.hc_norm.data, L.attn_gr.inject.data, ws.Xn, ws.inj, s);
            dense_w(ws.Xn, B, L.attn_gr.down, k::linear_silu_quarter(ws.r));
        }
        dense_w(ws.r, B, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));

        if (L.qsa) {
            const QsaWeights& qw = L.attn;
            const std::int32_t qi = dims::qsa_index(l);
            dense_w(ws.mix, B, qw.qkv, k::linear_store_bf16(ws.qkv));
            dense_bf(ws.mix, B, qw.idx_qk, k::linear_store_bf16(ws.idx));
            for (std::int32_t b = 0; b < B; ++b) {
                const QsaLayerState& qst = states[std::size_t(b)]->qsa(qi);
                const std::int32_t* pb   = d_positions + b;
                k::qsa_qk_norm_rope_kv_append(
                    qst.kv, ws.qkv + std::size_t(b) * dims::kQsaQkvRows,
                    qw.q_norm.data, qw.k_norm.data, pb, 1,
                    ws.q + std::size_t(b) * dims::kQsaHeads * dims::kQsaHeadDim,
                    ws.k + std::size_t(b) * dims::kQsaKvHeads * dims::kQsaHeadDim, s);
                k::indexer_prepare(
                    ws.idx + std::size_t(b) * dims::kIndexerRows, pb, 1,
                    qw.idx_q_norm.data, qw.idx_k_norm.data, qst.ring, qst.block_keys,
                    ws.q_idx + std::size_t(b) * dims::kIndexerHeads * dims::kIndexerHeadDim, s,
                    nullptr, nullptr, qst.ring_mrope);
                k::indexer_score_topk(
                    ws.q_idx + std::size_t(b) * dims::kIndexerHeads * dims::kIndexerHeadDim,
                    qst.block_keys, pb, 1, states[std::size_t(b)]->max_blocks(),
                    ws.score_ws, ws.score_ws_bytes,
                    ws.selected + std::size_t(b) * dims::kIndexerTopBlocks, ws.counts + b, s);
                k::qsa_attention(
                    qst.kv,
                    ws.q + std::size_t(b) * dims::kQsaHeads * dims::kQsaHeadDim,
                    ws.qkv + std::size_t(b) * dims::kQsaQkvRows,
                    pb, ws.selected + std::size_t(b) * dims::kIndexerTopBlocks, ws.counts + b, 1,
                    ws.attn_ws, ws.attn_ws_bytes,
                    ws.attn + std::size_t(b) * dims::kQsaAttnOut, s);
            }
            dense_w(ws.attn, B, qw.o, k::linear_gr_write(ws.X, ws.inj));
        } else {
            const GdnWeights& gw = L.gdn;
            const std::int32_t gi = dims::gdn_index(l);
            dense_w(ws.mix, B, gw.qkvz, k::linear_store_bf16(ws.qkvz));
            dense_bf(ws.mix, B, gw.ab, k::linear_store_f32(ws.ab));
            k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, B, s);
            for (std::int32_t b = 0; b < B; ++b) {
                k::gdn_conv_decode(ws.qkvz + std::size_t(b) * dims::kGdnQkvzRows,
                                   gw.conv.data, states[std::size_t(b)]->gdn_pool(), gi,
                                   states[std::size_t(b)]->gdn_control(),
                                   ws.conv_out + std::size_t(b) * dims::kGdnConvChannels, s);
                k::gdn_recurrent_decode(ws.conv_out + std::size_t(b) * dims::kGdnConvChannels,
                                        ws.g + std::size_t(b) * dims::kGdnValueHeads,
                                        ws.beta + std::size_t(b) * dims::kGdnValueHeads,
                                        states[std::size_t(b)]->gdn_pool(), gi,
                                        states[std::size_t(b)]->gdn_control(),
                                        ws.core + std::size_t(b) * dims::kGdnValueDim, s);
            }
            k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows,
                            gw.norm.data, ws.normed, B, s);
            dense_w(ws.normed, B, gw.out, k::linear_gr_write(ws.X, ws.inj));
        }

        if (L.mlp_gr.down.bf16 == nullptr && fwd.context().fp8_path != k::Fp8LinearPath::A8 &&
            B <= k::kGrNormDownMaxTokens) {
            k::gr_norm_down(ws.X, B, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                            L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
        } else {
            k::gr_norm(ws.X, B, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data, ws.Xn, ws.inj, s);
            dense_w(ws.Xn, B, L.mlp_gr.down, k::linear_silu_quarter(ws.r));
        }
        dense_w(ws.r, B, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));

        const k::MoeRoutingParams mr = fwd.context().moe_routing;
        dense_bf(ws.mix, B, L.moe.router, k::linear_store_f32(ws.router));
        k::moe_route_decode(ws.router, dims::kRouterRows, B, ws.moe_decode.idx, ws.moe_decode.wts,
                            s, mr);
        dense_w(ws.mix, B, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
        dense_w(ws.shared_h, B, L.moe.shared_down,
                k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows));
        k::moe_up_decode(ws.mix, B, ws.moe_decode.idx, L.experts, ws.moe_decode.act, true, s, mr);
        k::moe_down_combine_decode(ws.moe_decode.act, B, ws.moe_decode.idx, ws.moe_decode.wts,
                                   L.experts, ws.y_shared, ws.inj, ws.X, true, s, mr);
    }

    fwd.final_mixer(wts.mixer(), ws.X, B, ws.mix, s);
    fwd.lm_head(ws.mix, B, ws.logits, s);
}

void BatchedRunner::ensure_full_graph_captured() {
    if (graph_captured_ || !use_graphs_) return;
    cudaStream_t s = rt_.stream();
    std::vector<ModelState*> all_ptrs;
    all_ptrs.reserve(std::size_t(max_batch_));
    for (std::int32_t b = 0; b < max_batch_; ++b) all_ptrs.push_back(slots_[std::size_t(b)].get());

    DecodeGraphDefinition def;
    def.capture(s, [&] {
        run_forward_batched(all_ptrs,
                            static_cast<const std::int32_t*>(d_tokens_.p),
                            static_cast<const std::int32_t*>(d_positions_.p),
                            static_cast<const std::int32_t*>(d_ple_hist_.p),
                            max_batch_, s);
    });
    full_graph_.instantiate(def);
    full_graph_.upload(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    graph_captured_ = true;
}

void BatchedRunner::fork_rt_state_to_slot(std::int32_t slot, std::int32_t pos, cudaStream_t s) {
    ModelState& dst = *slots_.at(std::size_t(slot));
    dst.reset(s);
    rt_.state().copy_non_pos_state(stage_np_.p, cudaMemcpyDeviceToDevice, s);
    dst.restore_non_pos_state(stage_np_.p, cudaMemcpyDeviceToDevice, s);
    if (pos > 0) {
        rt_.state().copy_position_prefix(pos, stage_kv_.p, cudaMemcpyDeviceToDevice, s);
        dst.restore_position_prefix(pos, stage_kv_.p, cudaMemcpyDeviceToDevice, s);
    }
}

BatchedRunner::PrefixCacheEntry* BatchedRunner::find_prefix_cache(
    std::span<const std::int32_t> prompt) {
    for (auto& e : prefix_cache_) {
        if (e.tokens.size() == prompt.size() &&
            std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
            e.lru_tick = ++cache_tick_;
            return &e;
        }
    }
    return nullptr;
}

void BatchedRunner::save_prefix_cache(std::span<const std::int32_t> prompt, const float* d_logits,
                                      cudaStream_t s) {
    const std::int32_t n = static_cast<std::int32_t>(prompt.size());
    if (n <= 0 || n > kMaxPrefixCacheTokens) return;
    if (find_prefix_cache(prompt) != nullptr) return;

    const std::size_t np_bytes = rt_.state().non_pos_snapshot_bytes();
    const std::size_t kv_bytes = rt_.state().position_prefix_bytes(n);
    const std::size_t lg_bytes = std::size_t(dims::kVocab) * sizeof(float);

    if (prefix_cache_.size() >= kMaxPrefixCacheEntries) {
        auto victim = std::min_element(
            prefix_cache_.begin(), prefix_cache_.end(),
            [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                return a.lru_tick < b.lru_tick;
            });
        prefix_cache_.erase(victim);
    }
    PrefixCacheEntry entry;
    entry.tokens.assign(prompt.begin(), prompt.end());
    entry.non_pos      = DeviceBuffer(np_bytes);
    entry.pos_kv       = DeviceBuffer(kv_bytes);
    entry.first_logits = DeviceBuffer(lg_bytes);
    entry.lru_tick     = ++cache_tick_;

    rt_.state().copy_non_pos_state(entry.non_pos.p, cudaMemcpyDeviceToDevice, s);
    rt_.state().copy_position_prefix(n, entry.pos_kv.p, cudaMemcpyDeviceToDevice, s);
    CUDA_CHECK(cudaMemcpyAsync(entry.first_logits.p, d_logits, lg_bytes,
                               cudaMemcpyDeviceToDevice, s));
    prefix_cache_.push_back(std::move(entry));
}

void BatchedRunner::prefill_into_slot(std::int32_t slot,
                                      std::span<const std::int32_t> prompt,
                                      bool allow_prefix_reuse,
                                      const k::SamplingConfig& sampling,
                                      std::int32_t& out_reused,
                                      std::int32_t& out_first_token,
                                      double& out_prefill_ms) {
    const auto t0        = std::chrono::steady_clock::now();
    cudaStream_t s       = rt_.stream();
    Workspace& ws        = rt_.ws();
    Forward& fwd         = rt_.forward();
    const std::int32_t n = static_cast<std::int32_t>(prompt.size());

    // Reset per-slot penalty counts & upload per-slot SamplingConfig
    CUDA_CHECK(cudaMemsetAsync(token_counts_.at(std::size_t(slot)).p, 0,
                               std::size_t(dims::kVocab) * sizeof(std::int32_t), s));
    k::SamplingConfig cfg = sampling;
    cfg.token_counts      = static_cast<std::int32_t*>(token_counts_.at(std::size_t(slot)).p);
    auto* d_cfg           = static_cast<k::SamplingConfig*>(d_sample_cfgs_.p) + slot;
    CUDA_CHECK(cudaMemcpyAsync(d_cfg, &cfg, sizeof(k::SamplingConfig),
                               cudaMemcpyHostToDevice, s));

    PrefixCacheEntry* hit = allow_prefix_reuse ? find_prefix_cache(prompt) : nullptr;
    if (hit != nullptr) {
        ModelState& dst = *slots_.at(std::size_t(slot));
        dst.reset(s);
        dst.restore_non_pos_state(hit->non_pos.p, cudaMemcpyDeviceToDevice, s);
        dst.restore_position_prefix(n, hit->pos_kv.p, cudaMemcpyDeviceToDevice, s);
        CUDA_CHECK(cudaMemcpyAsync(ws.logits, hit->first_logits.p,
                                   std::size_t(dims::kVocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
        out_reused = n;
    } else {
        rt_.reset_sequence();
        if (allow_prefix_reuse && n >= 2) {
            rt_.prefill(prompt.subspan(0, std::size_t(n - 1)), nullptr,
                        prompt[std::size_t(n - 1)]);
            rt_.prefill(prompt.subspan(std::size_t(n - 1), 1));
        } else {
            rt_.prefill(prompt);
        }
        const std::int32_t rows = rt_.last_rows();
        if (rows <= 0) throw std::logic_error("BatchedRunner::prefill_into_slot: no prefill rows");
        const float* x_last = ws.X + std::size_t(rows - 1) * dims::kStreamHidden;
        fwd.final_mixer(rt_.weights().mixer(), x_last, 1, ws.mix, s);
        fwd.lm_head(ws.mix, 1, ws.logits, s);
        fork_rt_state_to_slot(slot, n, s);
        if (allow_prefix_reuse) {
            save_prefix_cache(prompt, ws.logits, s);
        }
        rt_.clear_last_rows();
        out_reused = 0;
    }

    // Sample first generated token at position n - 1 with kSamplePurposePrefill (exact parity w/ StepRunner::first_token)
    const std::int32_t pos_first = n - 1;
    CUDA_CHECK(cudaMemcpyAsync(d_prefill_pos_.p, &pos_first, sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    k::sample(ws.logits, 1, dims::kVocab, d_cfg,
              static_cast<const std::int32_t*>(d_prefill_pos_.p),
              k::kSamplePurposePrefill,
              static_cast<std::int32_t*>(d_sampled_.p),
              ws.sample_ws, ws.sample_ws_bytes, s);
    CUDA_CHECK(cudaMemcpyAsync(&out_first_token, d_sampled_.p, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    out_prefill_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void BatchedRunner::step_active(const std::vector<BatchedSlotInput>& active,
                                std::vector<std::int32_t>& out_tokens) {
    const std::int32_t B = static_cast<std::int32_t>(active.size());
    if (B <= 0 || B > max_batch_) {
        throw std::invalid_argument("BatchedRunner::step_active: invalid active count");
    }
    cudaStream_t s = rt_.stream();
    Workspace& ws  = rt_.ws();

    bool is_full_ordered = (B == max_batch_);
    std::vector<ModelState*> state_ptrs;
    state_ptrs.reserve(std::size_t(B));
    for (std::int32_t i = 0; i < B; ++i) {
        const auto& a = active[std::size_t(i)];
        if (a.slot != i) is_full_ordered = false;
        h_tokens_[std::size_t(i)]        = a.token;
        h_positions_[std::size_t(i)]     = a.pos;
        h_ple_hist_[std::size_t(i) * 2]  = a.prev1;
        h_ple_hist_[std::size_t(i) * 2 + 1] = a.prev2;
        state_ptrs.push_back(slots_.at(std::size_t(a.slot)).get());
    }

    if (!rt_.ple_in_vram()) {
        auto* dst_host = rt_.ple_staging_host();
        for (std::int32_t i = 0; i < B; ++i) {
            const auto& a = active[std::size_t(i)];
            qwengine::io::NgramHistory nh{a.prev1, a.prev2};
            rt_.ple_store().gather_tokens(&a.token, 1, nh,
                                          dst_host + std::size_t(i) * dims::kHidden);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(d_tokens_.p, h_tokens_.data(),
                               std::size_t(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_positions_.p, h_positions_.data(),
                               std::size_t(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_ple_hist_.p, h_ple_hist_.data(),
                               std::size_t(B) * 2 * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));

    if (is_full_ordered && use_graphs_) {
        ensure_full_graph_captured();
        full_graph_.launch(s);
    } else {
        run_forward_batched(state_ptrs,
                            static_cast<const std::int32_t*>(d_tokens_.p),
                            static_cast<const std::int32_t*>(d_positions_.p),
                            static_cast<const std::int32_t*>(d_ple_hist_.p),
                            B, s);
    }

    // Sample 1 token per active slot using its OWN SamplingConfig, token_counts, and position (exact B=1 parity)
    auto* d_cfgs_base = static_cast<const k::SamplingConfig*>(d_sample_cfgs_.p);
    auto* d_pos_base  = static_cast<const std::int32_t*>(d_positions_.p);
    auto* d_out_base  = static_cast<std::int32_t*>(d_sampled_.p);
    for (std::int32_t i = 0; i < B; ++i) {
        const std::int32_t slot_id = active[std::size_t(i)].slot;
        k::sample(ws.logits + std::size_t(i) * dims::kVocab, 1, dims::kVocab,
                  d_cfgs_base + slot_id, d_pos_base + i, k::kSamplePurposeDecode,
                  d_out_base + i, ws.sample_ws, ws.sample_ws_bytes, s);
    }

    out_tokens.resize(std::size_t(B));
    CUDA_CHECK(cudaMemcpyAsync(out_tokens.data(), d_sampled_.p,
                               std::size_t(B) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void BatchedRunner::advance_slot_forced(const BatchedSlotInput& in) {
    cudaStream_t s = rt_.stream();
    if (!rt_.ple_in_vram()) {
        qwengine::io::NgramHistory nh{in.prev1, in.prev2};
        rt_.ple_store().gather_tokens(&in.token, 1, nh, rt_.ple_staging_host());
    }
    const std::int32_t hist[2] = {in.prev1, in.prev2};
    CUDA_CHECK(cudaMemcpyAsync(d_tokens_.p, &in.token, sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_positions_.p, &in.pos, sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_ple_hist_.p, hist, sizeof(hist),
                               cudaMemcpyHostToDevice, s));
    std::vector<ModelState*> solo = {slots_.at(std::size_t(in.slot)).get()};
    run_forward_batched(solo,
                        static_cast<const std::int32_t*>(d_tokens_.p),
                        static_cast<const std::int32_t*>(d_positions_.p),
                        static_cast<const std::int32_t*>(d_ple_hist_.p),
                        1, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
}

} // namespace qwengine::model
