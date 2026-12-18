#pragma once

// GPU-resident NVFP4 Mixture-of-Experts kernels for Qwen4-35B-A3B:
//   256 routed experts, top-8 softmax-renormalized routing, hidden=2048, inter=512.
//
// Model semantics (per token t, MoE input x = mix bf16 [T][2048]):
//   p_e  = softmax(router_logits[t][0..255])          (FP32, stride 257: col 256 is shared gate)
//   top-8 over router_logits[t][0..255]               (ties -> lower expert id)
//   w_k  = p_{e_k} / sum_{j=0..7} p_{e_j}             (norm_topk_prob = true, FP32)
//   y[t] = sum_k w_k * down_{e_k}(silu(gate_{e_k} x) * (up_{e_k} x)) + y_shared[t]
//   X[t][s] += inj[t][s] * y[t]                       (4-stream GR residual write)
//
// NVFP4 expert weight storage (per layer, 100% GPU-resident):
//   w13           u8   [256][1024][1024]  interleaved: row 2i = gate i, row 2i+1 = up i (E2M1x2)
//   w13_scale     u8   [256][1024][128]   E4M3 block scales per 16 elements
//   w13_gate_fac  f32  [256]              gate_proj.weight_scale_2 per expert
//   w13_up_fac    f32  [256]              up_proj.weight_scale_2 per expert
//   w2            u8   [256][2048][256]   down_proj packed E2M1x2
//   w2_scale      u8   [256][2048][32]    E4M3 block scales per 16 elements
//   w2_fac        f32  [256]              down_proj.weight_scale_2 per expert

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

struct Nvfp4Experts {
    const std::uint8_t* w13           = nullptr;  // [256][1024][1024]
    const std::uint8_t* w13_scale     = nullptr;  // [256][1024][128]
    const float* w13_gate_factor      = nullptr;  // [256]
    const float* w13_up_factor        = nullptr;  // [256]
    const std::uint8_t* w2            = nullptr;  // [256][2048][256]
    const std::uint8_t* w2_scale      = nullptr;  // [256][2048][32]
    const float* w2_factor            = nullptr;  // [256]
};

// Runtime MoE top-K and entropy-gated adaptive routing configuration.
// Default (base_k=8, boost_k=8, entropy_threshold=-1.0f) selects the exact bit-identical
// specialized top-8 kernels with zero overhead.
struct MoeRoutingParams {
    std::int32_t base_k     = dims::kTopK;
    std::int32_t boost_k    = dims::kTopK;
    float entropy_threshold = -1.0f;

    [[nodiscard]] constexpr bool entropy_enabled() const noexcept {
        return entropy_threshold >= 0.0f && boost_k > base_k;
    }
    [[nodiscard]] constexpr std::int32_t max_k() const noexcept {
        return entropy_enabled() ? boost_k : base_k;
    }
    [[nodiscard]] constexpr bool is_default_top8() const noexcept {
        return !entropy_enabled() && base_k == dims::kTopK;
    }
};

// ------------------------------------------------------------------------------------- decode
// Decode/verify (1 <= M <= 8, CUDA-graph capturable, deterministic, PDL-capable).
// Sized by max_top_k (<= 8: 66,048 B; 9..16: 132,096 B). Workspace aliases moe_decode over
// moe_prefill inside Stage 3 at max_top_k=16 so runtime top_k changes require zero reallocation
// and add 0 B VRAM.

struct MoeDecodeWorkspace {
    std::int32_t* idx      = nullptr;  // [8][max_top_k]
    float* wts             = nullptr;  // [8][max_top_k]
    __nv_bfloat16* act     = nullptr;  // [8][max_top_k][512]
    std::size_t bytes      = 0;
    std::int32_t max_top_k = 0;
};

std::size_t moe_decode_workspace_bytes(std::int32_t max_top_k = dims::kMaxTopK);
MoeDecodeWorkspace make_moe_decode_workspace(void* base,
                                             std::int32_t max_top_k = dims::kMaxTopK);  // 256-byte aligned
void require_moe_decode_workspace(const MoeDecodeWorkspace& ws, MoeRoutingParams routing);

// Softmax + top-K (or entropy-gated adaptive base_k/boost_k) + renormalize over router_logits [M][router_ld].
// Inactive slots (base_k..max_k-1 on low-entropy tokens) are written with idx = -1, wts = 0.0f.
void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream,
                      MoeRoutingParams routing = {});

// Routed expert gate/up + SwiGLU: x bf16 [M][2048] -> act bf16 [M][max_k][512].
void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                   MoeRoutingParams routing = {});

// Routed expert down + weighted sum + y_shared + 4-stream GR write into X FP32 [M][4][2048].
void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream,
                             MoeRoutingParams routing = {});

// ------------------------------------------------------------------------------------- prefill
// Prefill (eager, any T >= 1): expert-grouped BF16 tensor-core GEMMs over on-the-fly decoded NVFP4.

struct MoePrefillWorkspace {
    std::int32_t* idx        = nullptr;  // [max_pairs]
    float* wts               = nullptr;  // [max_pairs]
    std::int32_t* counts     = nullptr;  // [256]
    std::int32_t* tiles_n    = nullptr;  // [1]
    int4* tiles              = nullptr;  // [max_tiles]: {expert, pair_begin, count, 0}
    std::int32_t* pair_token = nullptr;  // [max_pairs]
    std::int32_t* pair_dst   = nullptr;  // [max_pairs]
    __nv_bfloat16* act       = nullptr;  // [max_pairs][512]
    __nv_bfloat16* down      = nullptr;  // [max_pairs][2048]
    std::int32_t max_pairs   = 0;
    std::int32_t max_tiles   = 0;
};

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens,
                                        std::int32_t max_top_k = dims::kTopK);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens,
                                               std::int32_t max_top_k = dims::kTopK);

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 MoeRoutingParams routing = {});

}  // namespace qwengine::kernels
