// Unit & numerical parity tests for 16 GB VRAM Hybrid MoE Offload:
//   - AVX-512 BF16 / scalar CpuMoeExecutor vs GPU-resident NVFP4 decode kernels (M = 1, 4, 8)
//   - ExpertOffloadManager in Cache (LRU + PCIe DMA), Cpu (AVX-512), and Hybrid (GPU cache + CPU
//     cold misses + async background promotion) modes
//   - Double-buffered async DMA Prefill staging (T = 4 cache path + T = 35 full-layer DMA)
//   - Micro-benchmark comparing per-layer decode latency across GPU, Cache, Cpu, and Hybrid.
#include "core/arena.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_cpu_avx512.h"
#include "model/expert_offload.h"
#include "model/workspace.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <tuple>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;
using namespace qwengine::model;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kE    = dims::kExperts;      // 256
constexpr int kRld  = dims::kRouterRows;   // 257

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

double rel_rmse(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "rel_rmse size mismatch");
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        err2 += d * d;
        ref2 += double(b[i]) * double(b[i]);
    }
    return std::sqrt(err2 / std::max(ref2, 1e-12));
}

void fill_layer_experts(std::uint8_t* base, int active_experts, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> nib(0, 15);
    std::uniform_int_distribution<int> exp(4, 9);
    std::uniform_int_distribution<int> man(0, 7);

    auto* w13  = base + ExpertLayerLayout::kOffW13Codes;
    auto* s13  = base + ExpertLayerLayout::kOffW13Scales;
    auto* gfac = reinterpret_cast<float*>(base + ExpertLayerLayout::kOffW13GateF);
    auto* ufac = reinterpret_cast<float*>(base + ExpertLayerLayout::kOffW13UpF);
    auto* w2   = base + ExpertLayerLayout::kOffW2Codes;
    auto* s2   = base + ExpertLayerLayout::kOffW2Scales;
    auto* dfac = reinterpret_cast<float*>(base + ExpertLayerLayout::kOffW2F);

    for (int e = 0; e < kE; ++e) {
        gfac[e] = 0.015f + 0.002f * float(e % 7);
        ufac[e] = 0.031f + 0.003f * float((e + 3) % 5);
        dfac[e] = 0.020f + 0.001f * float(e % 9);
    }
    for (int e = 0; e < active_experts; ++e) {
        std::uint8_t* c13 = w13 + std::uint64_t(e) * ExpertLayerLayout::kW13CodeExp;
        std::uint8_t* sc1 = s13 + std::uint64_t(e) * ExpertLayerLayout::kW13ScaleExp;
        for (std::uint64_t i = 0; i < ExpertLayerLayout::kW13CodeExp; ++i) {
            c13[i] = std::uint8_t((nib(rng) & 0xF) | ((nib(rng) & 0xF) << 4));
        }
        for (std::uint64_t i = 0; i < ExpertLayerLayout::kW13ScaleExp; ++i) {
            sc1[i] = std::uint8_t((exp(rng) << 3) | man(rng));
        }
        std::uint8_t* c2  = w2 + std::uint64_t(e) * ExpertLayerLayout::kW2CodeExp;
        std::uint8_t* sc2 = s2 + std::uint64_t(e) * ExpertLayerLayout::kW2ScaleExp;
        for (std::uint64_t i = 0; i < ExpertLayerLayout::kW2CodeExp; ++i) {
            c2[i] = std::uint8_t((nib(rng) & 0xF) | ((nib(rng) & 0xF) << 4));
        }
        for (std::uint64_t i = 0; i < ExpertLayerLayout::kW2ScaleExp; ++i) {
            sc2[i] = std::uint8_t((exp(rng) << 3) | man(rng));
        }
    }
}

void test_workspace_aliasing_invariants() {
    auto addr = [](const void* p) -> std::uintptr_t {
        return reinterpret_cast<std::uintptr_t>(p);
    };
    auto disjoint = [&](const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
        if (!a || !b || a_bytes == 0 || b_bytes == 0) return true;
        const std::uintptr_t a0 = addr(a), a1 = a0 + a_bytes;
        const std::uintptr_t b0 = addr(b), b1 = b0 + b_bytes;
        return a1 <= b0 || b1 <= a0;
    };

    // Synthetic 256-byte aligned non-null base (WorkspaceBuffer::view only computes pointer offsets).
    void* dummy_base = reinterpret_cast<void*>(std::uintptr_t{0x100000000ull});

    for (const auto& [max_tokens, max_blocks, label] :
         std::vector<std::tuple<int32_t, int32_t, const char*>>{
             {8, 64, "tiny_8"},
             {4096, 32768, "ctx_128k"},
             {4096, 262144, "ctx_1m"},
         }) {
        WorkspaceOptions o;
        o.max_tokens   = max_tokens;
        o.logit_rows   = 16;
        o.max_blocks   = max_blocks;
        o.moe_max_topk = 8;
        const std::size_t total = WorkspaceBuffer::device_bytes(o);
        const Workspace w       = WorkspaceBuffer::view(o, dummy_base, total);

        const std::size_t T          = static_cast<std::size_t>(max_tokens);
        const std::size_t sel_bytes  = T * dims::kIndexerTopBlocks * sizeof(int32_t);
        const std::size_t cnt_bytes  = T * sizeof(int32_t);
        const std::size_t attn_bytes = T * dims::kQsaAttnOut * sizeof(__nv_bfloat16);
        const std::uintptr_t st0     = addr(w.stage_scratch);
        const std::uintptr_t st1     = st0 + w.stage_scratch_bytes;

        // 1. Stage 2: score_ws and attn_ws alias at the exact same base offset while staying
        //    strictly disjoint from selected, counts, and attn.
        if (w.score_ws && w.attn_ws) {
            require(w.attn_ws == w.score_ws, "attn_ws must alias score_ws at identical base");
        }
        require(disjoint(w.selected, sel_bytes, w.score_ws, w.score_ws_bytes),
                "selected overlaps score_ws");
        require(disjoint(w.selected, sel_bytes, w.attn_ws, w.attn_ws_bytes),
                "selected overlaps attn_ws");
        require(disjoint(w.counts, cnt_bytes, w.score_ws, w.score_ws_bytes),
                "counts overlaps score_ws");
        require(disjoint(w.counts, cnt_bytes, w.attn_ws, w.attn_ws_bytes),
                "counts overlaps attn_ws");
        require(disjoint(w.attn, attn_bytes, w.attn_ws, w.attn_ws_bytes),
                "attn overlaps attn_ws");
        if (w.score_ws) {
            require(addr(w.score_ws) >= st0 && addr(w.score_ws) + w.score_ws_bytes <= st1,
                    "score_ws outside stage_scratch");
        }
        if (w.attn_ws) {
            require(addr(w.attn_ws) >= st0 && addr(w.attn_ws) + w.attn_ws_bytes <= st1,
                    "attn_ws outside stage_scratch");
        }

        // 2. Stage 3: moe_decode aliases moe_prefill at full kMaxTopK=16 (132,096 B) inside
        //    stage_scratch (0 B permanent VRAM) while staying disjoint from router/shared/y_shared.
        require(w.moe_decode.idx == w.moe_prefill.idx,
                "moe_decode must alias moe_prefill inside Stage 3");
        require(w.moe_decode.bytes == moe_decode_workspace_bytes(dims::kMaxTopK) &&
                    w.moe_decode.max_top_k == dims::kMaxTopK,
                "workspace moe_decode must support up to kMaxTopK=16");
        require(addr(w.moe_decode.idx) >= st0 &&
                    addr(w.moe_decode.idx) + w.moe_decode.bytes <= st1,
                "moe_decode outside stage_scratch");
        require(disjoint(w.router, T * dims::kRouterRows * sizeof(float), w.moe_decode.idx,
                         w.moe_decode.bytes),
                "router overlaps moe_decode");
        require(disjoint(w.shared_h, T * dims::kSharedInter * sizeof(__nv_bfloat16),
                         w.moe_decode.idx, w.moe_decode.bytes),
                "shared_h overlaps moe_decode");
        require(disjoint(w.y_shared, T * dims::kHidden * sizeof(float), w.moe_decode.idx,
                         w.moe_decode.bytes),
                "y_shared overlaps moe_decode");
        require(addr(w.c_record) >= st1, "c_record must remain outside stage_scratch");

        // 3. At 1M ctx (score_ws = 256 MiB >> attn_ws = 4.16 MiB), attn_ws adds literally 0 B.
        if (max_blocks == 262144) {
            require(w.score_ws_bytes == 268435456ull && w.score_ws_bytes >= w.attn_ws_bytes,
                    "1M ctx score_ws (256 MiB) must dominate attn_ws (0 B extra VRAM)");
            const std::size_t qsa_end =
                (addr(w.score_ws) - st0) + ((w.score_ws_bytes + 255ull) & ~std::size_t{255ull});
            require(w.stage_scratch_bytes == qsa_end,
                    "1M ctx Stage 2 must add 0 B beyond score_ws");
        }
        std::cout << "  workspace_aliasing [" << label << "] total=" << total
                  << " B, stage_scratch=" << w.stage_scratch_bytes
                  << " B, score_ws=" << w.score_ws_bytes << " B, attn_ws=" << w.attn_ws_bytes
                  << " B ok\n";
    }
}

void run_tests() {
    std::cout << "[test_hybrid_moe]\n";
    test_workspace_aliasing_invariants();
    std::cout << "  host AVX-512 BF16=" << (cpu_moe_has_avx512_bf16() ? "yes" : "no")
              << " default_cpu_threads=" << cpu_moe_default_threads() << "\n";

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Allocate 2 contiguous host layers (2 * 432 MiB) + 1 GPU reference layer (432 MiB).
    HostRegion host_layers(2 * ExpertLayerLayout::kTotal);
    auto* h_l0 = reinterpret_cast<std::uint8_t*>(host_layers.data());
    auto* h_l1 = h_l0 + ExpertLayerLayout::kTotal;
    std::memset(h_l0, 0, 2 * ExpertLayerLayout::kTotal);
    constexpr int kActive = 32;
    fill_layer_experts(h_l0, kActive, 101);
    fill_layer_experts(h_l1, kActive, 202);
    const bool registered = host_layers.register_with_cuda();
    require(registered, "HostRegion::register_with_cuda failed");

    const Nvfp4Experts h_exp0   = ExpertLayerLayout::bind(h_l0);
    const Nvfp4Experts h_exp1   = ExpertLayerLayout::bind(h_l1);
    const Nvfp4Experts uva_exp0 = ExpertLayerLayout::bind(
        static_cast<std::uint8_t*>(host_layers.device_ptr()));
    const Nvfp4Experts uva_exp1 = ExpertLayerLayout::bind(
        static_cast<std::uint8_t*>(host_layers.device_ptr()) + ExpertLayerLayout::kTotal);

    DeviceBuffer d_ref_layer(ExpertLayerLayout::kTotal);
    CUDA_CHECK(cudaMemcpy(d_ref_layer.p, h_l0, ExpertLayerLayout::kTotal, cudaMemcpyHostToDevice));
    const Nvfp4Experts gpu_exp0 =
        ExpertLayerLayout::bind(static_cast<std::uint8_t*>(d_ref_layer.p));

    // Shared inputs for up to T=128 tokens (exercises double-buffered DMA path > kShortPrefillMaxT).
    constexpr int kMaxT = 128;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * kH);
    std::vector<float> h_router(std::size_t(kMaxT) * kRld, -1e9f);
    std::vector<float> h_yshared(std::size_t(kMaxT) * kH);
    std::vector<float> h_inj(std::size_t(kMaxT) * dims::kStreams);
    std::vector<float> h_X0(std::size_t(kMaxT) * dims::kStreamHidden);

    for (auto& v : h_x) v = __float2bfloat16_rn(fdist(rng));
    for (int t = 0; t < kMaxT; ++t) {
        for (int e = 0; e < kActive; ++e) {
            h_router[std::size_t(t) * kRld + e] = fdist(rng) * 3.0f;
        }
        h_router[std::size_t(t) * kRld + kE] = 0.25f;
    }
    for (auto& v : h_yshared) v = fdist(rng) * 0.2f;
    for (auto& v : h_inj) v = 0.5f + 0.5f * std::abs(fdist(rng));
    for (auto& v : h_X0) v = fdist(rng) * 0.5f;

    DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(h_router.size() * sizeof(float));
    DeviceBuffer d_yshared_src(h_yshared.size() * sizeof(float));
    DeviceBuffer d_yshared(h_yshared.size() * sizeof(float));
    DeviceBuffer d_inj(h_inj.size() * sizeof(float));
    DeviceBuffer d_X_ref(h_X0.size() * sizeof(float));
    DeviceBuffer d_X_test(h_X0.size() * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));

    d_x.copy_from_host(h_x.data(), d_x.bytes);
    d_router.copy_from_host(h_router.data(), d_router.bytes);
    d_yshared_src.copy_from_host(h_yshared.data(), d_yshared_src.bytes);
    d_inj.copy_from_host(h_inj.data(), d_inj.bytes);

    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    // 1. Test Cache, Cpu, and Hybrid decode parity across M = 1, 4, 8.
    for (MoeOffloadMode mode : {MoeOffloadMode::Cache, MoeOffloadMode::Cpu, MoeOffloadMode::Hybrid}) {
        ExpertOffloadOptions opt;
        opt.mode       = mode;
        opt.pool_bytes = (mode == MoeOffloadMode::Cpu) ? (440ull << 20) : (900ull << 20);
        opt.promote_hits = 1;  // exercise immediate promotion -> partial hit + partial miss -> warm hit
        ExpertOffloadManager mgr(opt);

        for (int M : {1, 4, 8}) {
            // GPU-resident reference.
            d_X_ref.copy_from_host(h_X0.data(), std::size_t(M) * dims::kStreamHidden * sizeof(float));
            CUDA_CHECK(cudaMemcpy(d_yshared.p, d_yshared_src.p,
                                  std::size_t(M) * kH * sizeof(float), cudaMemcpyDeviceToDevice));
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx, dec_ws.wts,
                             stream);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx, gpu_exp0,
                          dec_ws.act, false, stream);
            moe_down_combine_decode(dec_ws.act, M, dec_ws.idx, dec_ws.wts, gpu_exp0,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p),
                                    static_cast<float*>(d_X_ref.p), false, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref_out(std::size_t(M) * dims::kStreamHidden);
            d_X_ref.copy_to_host(ref_out.data(), ref_out.size() * sizeof(float));

            // Run 3 iterations to exercise cold miss, partial hit+miss, and warm cache hit!
            double max_err = 0.0;
            for (int iter = 0; iter < 3; ++iter) {
                d_X_test.copy_from_host(h_X0.data(),
                                        std::size_t(M) * dims::kStreamHidden * sizeof(float));
                CUDA_CHECK(cudaMemcpy(d_yshared.p, d_yshared_src.p,
                                      std::size_t(M) * kH * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
                moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx,
                                 dec_ws.wts, stream);
                mgr.run_decode(0, static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx,
                               dec_ws.wts, dec_ws.act, h_exp0, static_cast<float*>(d_yshared.p),
                               static_cast<const float*>(d_inj.p),
                               static_cast<float*>(d_X_test.p), stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> test_out(std::size_t(M) * dims::kStreamHidden);
                d_X_test.copy_to_host(test_out.data(), test_out.size() * sizeof(float));
                max_err = std::max(max_err, rel_rmse(test_out, ref_out));
            }

            std::cout << "  decode mode=" << moe_offload_mode_name(mode) << " M=" << M
                      << " max_rel_rmse=" << max_err << " hits=" << mgr.stats().cache_hits
                      << " misses=" << mgr.stats().cache_misses
                      << " cpu=" << mgr.stats().cpu_experts
                      << " promos=" << mgr.stats().promotions << "\n";
            const double tol = (mode == MoeOffloadMode::Cache) ? 1e-6 : 2e-4;
            require(max_err < tol, "hybrid decode parity exceeded tolerance");
        }
    }

    // 2. Test double-buffered Prefill DMA staging across layers 0 and 1 (T = 35).
    {
        ExpertOffloadOptions opt;
        opt.mode       = MoeOffloadMode::Hybrid;
        opt.pool_bytes = 900ull << 20;  // >= 2 * 432 MiB -> double-buffered!
        ExpertOffloadManager mgr(opt);
        require(mgr.double_buffered_prefill(), "expected double-buffered prefill with 900 MiB pool");

        // Reference: layer 0 then layer 1 GPU-resident prefill.
        d_X_ref.copy_from_host(h_X0.data(), std::size_t(kMaxT) * dims::kStreamHidden * sizeof(float));
        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, kMaxT, gpu_exp0, static_cast<const float*>(d_yshared_src.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_ref.p), pre_ws,
                    stream);
        CUDA_CHECK(cudaMemcpyAsync(d_ref_layer.p, h_l1, ExpertLayerLayout::kTotal,
                                   cudaMemcpyHostToDevice, stream));
        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, kMaxT, gpu_exp0, static_cast<const float*>(d_yshared_src.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_ref.p), pre_ws,
                    stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ref_pre(std::size_t(kMaxT) * dims::kStreamHidden);
        d_X_ref.copy_to_host(ref_pre.data(), ref_pre.size() * sizeof(float));

        // Double-buffered offload prefill: layer 0 prefetches layer 1 asynchronously!
        d_X_test.copy_from_host(h_X0.data(), std::size_t(kMaxT) * dims::kStreamHidden * sizeof(float));
        mgr.run_prefill(0, static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_router.p), kRld, kMaxT, h_exp0, uva_exp0,
                        static_cast<float*>(d_yshared_src.p), static_cast<const float*>(d_inj.p),
                        static_cast<float*>(d_X_test.p), pre_ws, dec_ws,
                        /*next_layer_slot=*/1, h_l1, stream);
        mgr.run_prefill(1, static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_router.p), kRld, kMaxT, h_exp1, uva_exp1,
                        static_cast<float*>(d_yshared_src.p), static_cast<const float*>(d_inj.p),
                        static_cast<float*>(d_X_test.p), pre_ws, dec_ws,
                        /*next_layer_slot=*/-1, nullptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> test_pre(std::size_t(kMaxT) * dims::kStreamHidden);
        d_X_test.copy_to_host(test_pre.data(), test_pre.size() * sizeof(float));

        const double pre_err = rel_rmse(test_pre, ref_pre);
        std::cout << "  prefill double-buf T=" << kMaxT << " (2 layers) rel_rmse=" << pre_err
                  << "\n";
        require(pre_err < 1e-6, "double-buffered prefill mismatch");

        // Restore gpu_exp0 for microbenchmark below.
        CUDA_CHECK(cudaMemcpy(d_ref_layer.p, h_l0, ExpertLayerLayout::kTotal, cudaMemcpyHostToDevice));
    }

    // 3. Per-layer M=1 and M=4 decode micro-benchmark (GPU vs Cache vs Cpu vs Hybrid).
    auto bench_us = [&](const char* label, int M, int iters, auto&& fn) {
        for (int i = 0; i < 5; ++i) fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
            double(iters);
        std::cout << "  bench " << label << " (M=" << M << "): " << us << " us/layer\n";
    };

    for (int M : {1, 4}) {
        moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx, dec_ws.wts,
                         stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bench_us("gpu_resident", M, 50, [&] {
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx, gpu_exp0,
                          dec_ws.act, false, stream);
            moe_down_combine_decode(dec_ws.act, M, dec_ws.idx, dec_ws.wts, gpu_exp0,
                                    static_cast<const float*>(d_yshared_src.p),
                                    static_cast<const float*>(d_inj.p),
                                    static_cast<float*>(d_X_test.p), false, stream);
        });

        {
            ExpertOffloadOptions opt;
            opt.mode       = MoeOffloadMode::Cpu;
            opt.pool_bytes = 0;
            ExpertOffloadManager mgr(opt);
            bench_us("cpu_avx512  ", M, 30, [&] {
                moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx,
                                 dec_ws.wts, stream);
                mgr.run_decode(0, static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx,
                               dec_ws.wts, dec_ws.act, h_exp0,
                               static_cast<float*>(d_yshared_src.p),
                               static_cast<const float*>(d_inj.p),
                               static_cast<float*>(d_X_test.p), stream);
            });
        }
        {
            ExpertOffloadOptions opt;
            opt.mode       = MoeOffloadMode::Cache;
            opt.pool_bytes = 256ull << 20;
            ExpertOffloadManager mgr(opt);
            bench_us("cache_cold  ", M, 15, [&] {
                mgr.invalidate_cache();
                moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx,
                                 dec_ws.wts, stream);
                mgr.run_decode(0, static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx,
                               dec_ws.wts, dec_ws.act, h_exp0,
                               static_cast<float*>(d_yshared_src.p),
                               static_cast<const float*>(d_inj.p),
                               static_cast<float*>(d_X_test.p), stream);
            });
            bench_us("cache_warm  ", M, 50, [&] {
                moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx,
                                 dec_ws.wts, stream);
                mgr.run_decode(0, static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx,
                               dec_ws.wts, dec_ws.act, h_exp0,
                               static_cast<float*>(d_yshared_src.p),
                               static_cast<const float*>(d_inj.p),
                               static_cast<float*>(d_X_test.p), stream);
            });
        }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "PASS\n";
}

}  // namespace

int main() {
    run_tests();
    return 0;
}
