// GPU kernel tests for NVFP4 MoE (decode/verify + prefill + separate gate/up factors) and
// startup FP8-row / NVFP4 expert quantization against FP64 CPU reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kI    = dims::kExpertInter;  // 512
constexpr int kE    = dims::kExperts;      // 256
constexpr int kRld  = dims::kRouterRows;   // 257

double e2m1_decode(uint8_t nibble) {
    static constexpr double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nibble & 0xF];
}

double e4m3_decode(uint8_t byte) {
    __nv_fp8_e4m3 v;
    v.__x = byte;
    return double(float(v));
}

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_nvfp4_moe_decode_and_prefill() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Keep E4M3 scales well-behaved positive finite values (exponent 4..9, mantissa 0..7).
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // Populate a subset of experts densely (all 256 allocated, router picks among 0..31 so CPU
    // oracle only needs to inspect active experts, keeping the test sub-second).
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kI / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0);
    std::vector<uint8_t> h_w13_s(w13_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    std::vector<uint8_t> h_w2(w2_bytes, 0);
    std::vector<uint8_t> h_w2_s(w2_scale_bytes, 0);

    constexpr int kActiveExperts = 24;
    for (int e = 0; e < kActiveExperts; ++e) {
        // Deliberately distinct gate vs up weight_scale_2 to verify row-parity factor selection!
        h_gfac[e] = 0.015f + 0.002f * float(e % 7);
        h_ufac[e] = 0.031f + 0.003f * float((e + 3) % 5);
        h_dfac[e] = 0.020f + 0.001f * float(e % 9);

        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 2); ++i) {
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 16); ++i) {
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 2); ++i) {
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 16); ++i) {
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);

    constexpr int kMaxT = 35;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_inj(kMaxT * 4 * sizeof(float));
    DeviceBuffer d_X_dec(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_X_pre(kMaxT * 4 * kH * sizeof(float));
    require(moe_decode_workspace_bytes(8) == 66048, "top_k=8 decode workspace must be 66,048 B");
    require(moe_decode_workspace_bytes(12) == 132096, "top_k=12 decode workspace must be 132,096 B");
    require(moe_decode_workspace_bytes(16) == 132096, "top_k=16 decode workspace must be 132,096 B");
    require(moe_decode_workspace_bytes() == 132096, "default decode workspace must be 132,096 B");

    DeviceBuffer d_dec_ws8(moe_decode_workspace_bytes(8));
    MoeDecodeWorkspace dec_ws8 = make_moe_decode_workspace(d_dec_ws8.p, 8);
    require(dec_ws8.bytes == 66048 && dec_ws8.max_top_k == 8, "dec_ws8 metadata mismatch");
    require_moe_decode_workspace(dec_ws8, MoeRoutingParams{8, 8, -1.0f});
    {
        bool threw = false;
        try {
            require_moe_decode_workspace(dec_ws8, MoeRoutingParams{12, 12, -1.0f});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "require_moe_decode_workspace must reject top_k=12 on 66,048 B ws");
    }

    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes(dims::kMaxTopK));
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT, dims::kMaxTopK));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p, dims::kMaxTopK);
    require(dec_ws.bytes == 132096 && dec_ws.max_top_k == 16, "dec_ws16 metadata mismatch");
    require_moe_decode_workspace(dec_ws, MoeRoutingParams{8, 8, -1.0f});
    require_moe_decode_workspace(dec_ws, MoeRoutingParams{12, 12, -1.0f});
    require_moe_decode_workspace(dec_ws, MoeRoutingParams{16, 16, -1.0f});
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT, dims::kMaxTopK);

    auto run_case = [&](int T, bool check_decode, MoeRoutingParams routing, bool mixed_entropy,
                        const char* label) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        std::vector<float> h_inj(std::size_t(T) * 4);
        std::vector<float> h_X0(std::size_t(T) * 4 * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            if (mixed_entropy && (t % 2 == 0)) {
                // Sharp low-entropy router logits: H(p) < 0.6 (must use base_k, zero out boost slots).
                for (int e = 0; e < kActiveExperts; ++e) {
                    h_router[std::size_t(t) * kRld + e] = (e == (t % 8)) ? 8.0f : (-2.0f + 0.1f * fdist(rng));
                }
            } else if (mixed_entropy) {
                // Flat high-entropy router logits: H(p) ~ log(24) = 3.17 (must boost to boost_k).
                for (int e = 0; e < kActiveExperts; ++e) {
                    h_router[std::size_t(t) * kRld + e] = 0.05f * fdist(rng);
                }
            } else {
                for (int e = 0; e < kActiveExperts; ++e) {
                    h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
                }
            }
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
        for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
        for (auto& v : h_X0) v = fdist(rng) * 0.2f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_pre.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, T, exp, static_cast<const float*>(d_yshared.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_pre.p), pre_ws,
                    nullptr, routing);

        std::vector<float> h_X_pre(h_X0.size());
        CUDA_CHECK(cudaMemcpy(h_X_pre.data(), d_X_pre.p, h_X_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const int max_k = routing.max_k();
        std::vector<int32_t> h_pre_idx(std::size_t(T) * max_k);
        std::vector<float> h_pre_wts(std::size_t(T) * max_k);
        CUDA_CHECK(cudaMemcpy(h_pre_idx.data(), pre_ws.idx, h_pre_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pre_wts.data(), pre_ws.wts, h_pre_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> h_X_dec;
        std::vector<int32_t> h_dec_idx;
        std::vector<float> h_dec_wts;
        if (check_decode) {
            const MoeDecodeWorkspace& active_dec_ws = (routing.max_k() <= 8) ? dec_ws8 : dec_ws;
            require_moe_decode_workspace(active_dec_ws, routing);
            CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, active_dec_ws.idx,
                             active_dec_ws.wts, nullptr, routing);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, active_dec_ws.idx, exp,
                          active_dec_ws.act, false, nullptr, routing);
            moe_down_combine_decode(active_dec_ws.act, T, active_dec_ws.idx, active_dec_ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_dec.p),
                                    false, nullptr, routing);
            h_X_dec.resize(h_X0.size());
            h_dec_idx.resize(std::size_t(T) * max_k);
            h_dec_wts.resize(std::size_t(T) * max_k);
            CUDA_CHECK(cudaMemcpy(h_X_dec.data(), d_X_dec.p, h_X_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_dec_idx.data(), active_dec_ws.idx, h_dec_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_dec_wts.data(), active_dec_ws.wts, h_dec_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU FP64 oracle for tokens 0, 1 (if mixed_entropy), and T-1.
        std::vector<int> check_tokens = {0};
        if (mixed_entropy && T > 1) check_tokens.push_back(1);
        if (T > 2 || (!mixed_entropy && T > 1)) check_tokens.push_back(T - 1);
        double max_rel_pre = 0.0, max_rel_dec = 0.0, max_rel_diff = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            double entropy = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] /= sum_exp;
                entropy -= probs[e] * std::log(probs[e] + 1e-12);
            }
            const int active_k =
                (routing.entropy_enabled() && entropy >= double(routing.entropy_threshold))
                    ? routing.boost_k
                    : routing.base_k;
            // Verify inactive slots carry sentinel idx == -1 and wts == 0.0f.
            for (int k = 0; k < max_k; ++k) {
                if (k < active_k) {
                    require(h_pre_idx[std::size_t(t) * max_k + k] >= 0, "prefill active slot idx < 0");
                    if (check_decode) {
                        require(h_dec_idx[std::size_t(t) * max_k + k] >= 0, "decode active slot idx < 0");
                    }
                } else {
                    require(h_pre_idx[std::size_t(t) * max_k + k] == -1 &&
                                h_pre_wts[std::size_t(t) * max_k + k] == 0.0f,
                            "prefill inactive entropy slot must be (-1, 0.0)");
                    if (check_decode) {
                        require(h_dec_idx[std::size_t(t) * max_k + k] == -1 &&
                                    h_dec_wts[std::size_t(t) * max_k + k] == 0.0f,
                                "decode inactive entropy slot must be (-1, 0.0)");
                    }
                }
            }
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + active_k, order.end(), [&](int a, int b) {
                if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                return a < b;
            });
            double wsum = 0.0;
            for (int k = 0; k < active_k; ++k) wsum += probs[order[k]];

            std::vector<double> y_acc(kH, 0.0);
            for (int h = 0; h < kH; ++h) y_acc[h] = double(h_yshared[std::size_t(t) * kH + h]);

            for (int k = 0; k < active_k; ++k) {
                const int e = order[k];
                const double wk = probs[e] / wsum;
                const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
                const uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
                std::vector<double> act(kI);
                for (int i = 0; i < kI; ++i) {
                    double acc_g = 0.0, acc_u = 0.0;
                    const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                    const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                    const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                    const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                    for (int blk = 0; blk < kH / 16; ++blk) {
                        const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                        const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t bg = rg[blk * 8 + j];
                            const uint8_t bu = ru[blk * 8 + j];
                            const double x0 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                            const double x1 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                            acc_g += (e2m1_decode(bg & 0xF) * x0 + e2m1_decode(bg >> 4) * x1) * sc_g;
                            acc_u += (e2m1_decode(bu & 0xF) * x0 + e2m1_decode(bu >> 4) * x1) * sc_u;
                        }
                    }
                    // Act is rounded to BF16 between up and down projections.
                    act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                }
                const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
                const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
                for (int h = 0; h < kH; ++h) {
                    double acc = 0.0;
                    const uint8_t* r2 = w2_e + std::size_t(h) * (kI / 2);
                    const uint8_t* s2 = s2_e + std::size_t(h) * (kI / 16);
                    for (int blk = 0; blk < kI / 16; ++blk) {
                        const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t b = r2[blk * 8 + j];
                            acc += (e2m1_decode(b & 0xF) * act[blk * 16 + 2 * j] +
                                    e2m1_decode(b >> 4) * act[blk * 16 + 2 * j + 1]) * sc;
                        }
                    }
                    y_acc[h] += wk * acc;
                }
            }

            double err_pre_sq = 0.0, err_dec_sq = 0.0, diff_sq = 0.0, ref_sq = 0.0;
            for (int s = 0; s < 4; ++s) {
                const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                for (int h = 0; h < kH; ++h) {
                    const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                    const double ref = double(h_X0[idx]) + inj_s * y_acc[h];
                    const double vp  = double(h_X_pre[idx]);
                    err_pre_sq += (vp - ref) * (vp - ref);
                    ref_sq     += ref * ref;
                    if (check_decode) {
                        const double vd = double(h_X_dec[idx]);
                        err_dec_sq += (vd - ref) * (vd - ref);
                        diff_sq    += (vd - vp) * (vd - vp);
                    }
                }
            }
            max_rel_pre = std::max(max_rel_pre, std::sqrt(err_pre_sq / ref_sq));
            if (check_decode) {
                max_rel_dec  = std::max(max_rel_dec, std::sqrt(err_dec_sq / ref_sq));
                max_rel_diff = std::max(max_rel_diff, std::sqrt(diff_sq / ref_sq));
            }
        }
        std::cout << "  MoE [" << label << "] T=" << T << " prefill_rel_rmse=" << max_rel_pre;
        if (check_decode) {
            std::cout << " decode_rel_rmse=" << max_rel_dec << " dec_vs_pre=" << max_rel_diff;
        }
        std::cout << "\n";
        require(max_rel_pre < 1.5e-2, "NVFP4 MoE prefill relative RMSE too large");
        if (check_decode) {
            require(max_rel_dec < 5e-3, "NVFP4 MoE decode relative RMSE too large");
            require(max_rel_diff < 1.5e-2, "NVFP4 MoE decode vs prefill mismatch");
        }
    };

    // 1. Default top-8 (bit-exact fast path).
    const MoeRoutingParams r_top8{8, 8, -1.0f};
    run_case(1, true, r_top8, false, "top8");
    run_case(4, true, r_top8, false, "top8");
    run_case(8, true, r_top8, false, "top8");
    run_case(35, false, r_top8, false, "top8");

    // 2. Fixed boosted top-12 & top-16.
    const MoeRoutingParams r_top12{12, 12, -1.0f};
    run_case(1, true, r_top12, false, "top12");
    run_case(8, true, r_top12, false, "top12");
    run_case(35, false, r_top12, false, "top12");

    const MoeRoutingParams r_top16{16, 16, -1.0f};
    run_case(1, true, r_top16, false, "top16");
    run_case(4, true, r_top16, false, "top16");
    run_case(8, true, r_top16, false, "top16");
    run_case(35, false, r_top16, false, "top16");

    // 3. Entropy-gated adaptive routing (mixed low-entropy + high-entropy tokens).
    const MoeRoutingParams r_ent12{8, 12, 1.6f};
    run_case(4, true, r_ent12, true, "ent8->12@1.6");
    run_case(8, true, r_ent12, true, "ent8->12@1.6");
    run_case(35, false, r_ent12, true, "ent8->12@1.6");

    const MoeRoutingParams r_ent16{8, 16, 2.0f};
    run_case(8, true, r_ent16, true, "ent8->16@2.0");
    run_case(35, false, r_ent16, true, "ent8->16@2.0");
}

void test_quantizers() {
    std::mt19937 rng(123);
    std::normal_distribution<float> ndist(0.0f, 0.03f);

    // 1. FP8 row quantizer round-trip.
    constexpr int N = 256, K = 2048;
    std::vector<__nv_bfloat16> h_src(N * K);
    for (auto& v : h_src) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_src(h_src.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_codes(N * K);
    DeviceBuffer d_scales(N * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_src.p, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_src.p), N, K,
                             static_cast<uint8_t*>(d_codes.p),
                             static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
    std::vector<uint8_t> h_codes(N * K);
    std::vector<__nv_bfloat16> h_scales(N);
    CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.p, h_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales.p, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double err_sq = 0.0, ref_sq = 0.0;
    for (int n = 0; n < N; ++n) {
        const double sc = bf16_to_f64(h_scales[n]);
        for (int k = 0; k < K; ++k) {
            const double ref = bf16_to_f64(h_src[n * K + k]);
            const double got = e4m3_decode(h_codes[n * K + k]) * sc;
            err_sq += (got - ref) * (got - ref);
            ref_sq += ref * ref;
        }
    }
    const double fp8_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_fp8_row rel_rmse=" << fp8_rel << "\n";
    require(fp8_rel < 0.04, "FP8 row quantization error too large");

    // 2. NVFP4 expert quantizer (interleaved gate_up) round-trip.
    constexpr int E = 4, EN = 2 * kI, EK = kH;
    std::vector<__nv_bfloat16> h_esrc(std::size_t(E) * EN * EK);
    for (auto& v : h_esrc) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_esrc(h_esrc.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ecodes(std::size_t(E) * EN * (EK / 2));
    DeviceBuffer d_escales(std::size_t(E) * EN * (EK / 16));
    DeviceBuffer d_efac(std::size_t(E) * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_esrc.p, h_esrc.data(), d_esrc.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_nvfp4_experts(static_cast<const __nv_bfloat16*>(d_esrc.p), E, EN, EK, true,
                                   static_cast<uint8_t*>(d_ecodes.p),
                                   static_cast<uint8_t*>(d_escales.p),
                                   static_cast<float*>(d_efac.p), nullptr);
    std::vector<uint8_t> h_ecodes(d_ecodes.bytes);
    std::vector<uint8_t> h_escales(d_escales.bytes);
    std::vector<float> h_efac(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_efac.data(), d_efac.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        const double fac = double(h_efac[e]);
        for (int row = 0; row < EN; ++row) {
            const int src_row = (row & 1) ? (kI + (row >> 1)) : (row >> 1);
            for (int blk = 0; blk < EK / 16; ++blk) {
                const double sc = e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (EK / 16) + blk]) * fac;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = h_ecodes[(std::size_t(e) * EN + row) * (EK / 2) + blk * 8 + j];
                    const double r0 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j]);
                    const double r1 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j + 1]);
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_nvfp4_experts rel_rmse=" << fp4_rel << "\n";
    require(fp4_rel < 0.16, "NVFP4 expert quantization error too large");

    // 3. FP8 block-128 expert quantizer (separate gate + up interleaved into w13) round-trip.
    constexpr int GN = kI, GK = kH;
    const int sr = GN / 128, sc_cols = GK / 128;
    std::vector<uint8_t> h_g8(std::size_t(E) * GN * GK), h_u8(std::size_t(E) * GN * GK);
    std::vector<float> h_gs(std::size_t(E) * sr * sc_cols), h_us(std::size_t(E) * sr * sc_cols);
    std::uniform_real_distribution<float> scdist(0.002f, 0.02f);
    for (auto& s : h_gs) s = scdist(rng);
    for (auto& s : h_us) s = scdist(rng);
    for (std::size_t i = 0; i < h_g8.size(); ++i) {
        h_g8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
        h_u8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
    }
    DeviceBuffer d_g8(h_g8.size()), d_u8(h_u8.size());
    DeviceBuffer d_gs(h_gs.size() * sizeof(float)), d_us(h_us.size() * sizeof(float));
    DeviceBuffer d_gfac2(E * sizeof(float)), d_ufac2(E * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_g8.p, h_g8.data(), h_g8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u8.p, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_us.p, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice));
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_g8.p),
                                           static_cast<const float*>(d_gs.p), E, GN, GK, 2, 0,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_gfac2.p), nullptr);
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_u8.p),
                                           static_cast<const float*>(d_us.p), E, GN, GK, 2, 1,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_ufac2.p), nullptr);
    std::vector<float> h_gf2(E), h_uf2(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gf2.data(), d_gfac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uf2.data(), d_ufac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        for (int row = 0; row < EN; ++row) {
            const bool is_up  = (row & 1) != 0;
            const int src_row = row >> 1;
            const double fac  = double(is_up ? h_uf2[e] : h_gf2[e]);
            const auto& src8  = is_up ? h_u8 : h_g8;
            const auto& srcs  = is_up ? h_us : h_gs;
            for (int blk = 0; blk < GK / 16; ++blk) {
                const double sc =
                    e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (GK / 16) + blk]) * fac;
                const double bs =
                    double(srcs[(std::size_t(e) * sr + (src_row >> 7)) * sc_cols + (blk >> 3)]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b =
                        h_ecodes[(std::size_t(e) * EN + row) * (GK / 2) + blk * 8 + j];
                    const std::size_t off =
                        (std::size_t(e) * GN + src_row) * GK + blk * 16 + 2 * j;
                    const double r0 = e4m3_decode(src8[off]) * bs;
                    const double r1 = e4m3_decode(src8[off + 1]) * bs;
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp8_fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_fp8_block128_to_nvfp4_experts rel_rmse=" << fp8_fp4_rel << "\n";
    require(fp8_fp4_rel < 0.16, "FP8->NVFP4 expert quantization error too large");
}

void bench_moe_prefill() {
    std::cout << "[bench_moe_prefill] E=" << kE << " H=" << kH << " I=" << kI << "\n";
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(16, 80);

    const std::size_t w13_bytes  = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13s_bytes = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes   = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2s_bytes  = std::size_t(kE) * kH * (kI / 16);

    std::vector<uint8_t> h_w13(w13_bytes), h_w13s(w13s_bytes), h_w2(w2_bytes), h_w2s(w2s_bytes);
    for (auto& b : h_w13) b = uint8_t(byte_dist(rng));
    for (auto& b : h_w13s) b = uint8_t(sc_dist(rng));
    for (auto& b : h_w2) b = uint8_t(byte_dist(rng));
    for (auto& b : h_w2s) b = uint8_t(sc_dist(rng));
    std::vector<float> h_fac(kE, 0.05f);

    DeviceBuffer d_w13(w13_bytes), d_w13s(w13s_bytes), d_w2(w2_bytes), d_w2s(w2s_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13s.p, h_w13s.data(), w13s_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2s.p, h_w2s.data(), w2s_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_fac.data(), d_gfac.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_fac.data(), d_ufac.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_fac.data(), d_dfac.bytes, cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);

    const std::size_t ws_k8  = moe_prefill_workspace_bytes(4096, 8);
    const std::size_t ws_k16 = moe_prefill_workspace_bytes(4096, 16);
    std::cout << "  workspace(T=4096, K=8)=" << (double(ws_k8) / (1024.0 * 1024.0))
              << " MiB, workspace(T=4096, K=16)=" << (double(ws_k16) / (1024.0 * 1024.0)) << " MiB\n";

    DeviceBuffer d_ws(ws_k16);
    MoePrefillWorkspace ws = make_moe_prefill_workspace(d_ws.p, 4096, 16);

    constexpr int kMaxT = 4096;
    DeviceBuffer d_x(std::size_t(kMaxT) * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_yshared(std::size_t(kMaxT) * kH * sizeof(float));
    DeviceBuffer d_X(std::size_t(kMaxT) * 4 * kH * sizeof(float));
    DeviceBuffer d_inj(std::size_t(kMaxT) * 4 * sizeof(float));
    DeviceBuffer d_logits(std::size_t(kMaxT) * kRld * sizeof(float));
    CUDA_CHECK(cudaMemset(d_x.p, 0, d_x.bytes));
    CUDA_CHECK(cudaMemset(d_yshared.p, 0, d_yshared.bytes));
    CUDA_CHECK(cudaMemset(d_X.p, 0, d_X.bytes));
    CUDA_CHECK(cudaMemset(d_inj.p, 0, d_inj.bytes));

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_logits_std(std::size_t(kMaxT) * kRld, 0.0f);
    std::vector<float> h_logits_mix(std::size_t(kMaxT) * kRld, 0.0f);
    for (int t = 0; t < kMaxT; ++t) {
        for (int e = 0; e < kE; ++e) {
            float v = nd(rng) + (e < 16 ? 0.5f : 0.0f);
            h_logits_std[std::size_t(t) * kRld + e] = v;
            // 80% sharp low-entropy (H < 1.6), 20% flat high-entropy (H > 2.5)
            h_logits_mix[std::size_t(t) * kRld + e] = (t % 5 == 0) ? (v * 0.2f) : (e == (t % kE) ? 10.0f : v * 0.1f);
        }
    }

    auto run_bench = [&](int T, MoeRoutingParams r, bool use_mix, const char* label) {
        CUDA_CHECK(cudaMemcpy(d_logits.p, use_mix ? h_logits_mix.data() : h_logits_std.data(),
                              std::size_t(T) * kRld * sizeof(float), cudaMemcpyHostToDevice));
        auto call = [&]() {
            moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_logits.p), kRld, T, exp,
                        static_cast<const float*>(d_yshared.p),
                        static_cast<const float*>(d_inj.p), static_cast<float*>(d_X.p), ws,
                        nullptr, r);
        };
        for (int i = 0; i < 15; ++i) call();
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        constexpr int kIters = 25;
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < kIters; ++i) call();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= kIters;
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        std::cout << "  [" << label << "] T=" << T << " -> 1L=" << ms << " ms | 40L=" << (ms * 40.0f)
                  << " ms\n";
    };

    // Warm up GPU boost clocks before measuring
    run_bench(4096, MoeRoutingParams{8, 8, -1.0f}, false, "warmup");
    run_bench(1024, MoeRoutingParams{8, 8, -1.0f}, false, "top8");
    run_bench(2048, MoeRoutingParams{8, 8, -1.0f}, false, "top8");
    run_bench(4096, MoeRoutingParams{8, 8, -1.0f}, false, "top8 (1x4096 slice)");
    run_bench(4096, MoeRoutingParams{12, 12, -1.0f}, false, "top12");
    run_bench(4096, MoeRoutingParams{16, 16, -1.0f}, false, "top16");
    run_bench(4096, MoeRoutingParams{8, 12, 1.6f}, true, "ent8->12@1.6(20%hard)");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_moe_prefill();
        return 0;
    }
    std::cout << "[test_nvfp4_moe]\n";
    test_nvfp4_moe_decode_and_prefill();
    test_quantizers();
    std::cout << "PASS\n";
    return 0;
}
