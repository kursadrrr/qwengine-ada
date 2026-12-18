#pragma once

// Multi-threaded AVX-512 BF16 / scalar CPU executor for offloaded NVFP4 MoE experts.
// Optimized for AMD Ryzen 9 7950X3D (16 physical Zen 4 cores with AVX-512F + AVX-512BW +
// AVX-512BF16) streaming directly from pinned DDR5 RAM (~65-75 GB/s).
//
// Supports arbitrary token batches M in [1, 8] and partial routing masks (any slot with
// idx[t*8 + k] < 0 is skipped so hybrid GPU-cache + CPU-miss execution shares the same path).

#include "kernels/moe/moe.h"

#include <cstdint>
#include <memory>

namespace qwengine::kernels {

// True when this binary was compiled with native AVX-512 BF16 dot-product support.
[[nodiscard]] bool cpu_moe_has_avx512_bf16() noexcept;

// Recommended physical core count for CPU MoE execution (e.g. 16 on Ryzen 9 7950X3D).
[[nodiscard]] int cpu_moe_default_threads() noexcept;

class CpuMoeExecutor {
public:
    // threads <= 0 selects cpu_moe_default_threads().
    explicit CpuMoeExecutor(int threads = 0, bool pin_physical_cores = true);
    ~CpuMoeExecutor();

    CpuMoeExecutor(const CpuMoeExecutor&)            = delete;
    CpuMoeExecutor& operator=(const CpuMoeExecutor&) = delete;

    [[nodiscard]] int num_threads() const noexcept;

    // Evaluates routed experts for M in [1, 8] tokens:
    //   x_bf16 : host BF16 bits [M][2048]
    //   idx    : host int32 [M][top_k]; slots with idx < 0 are skipped
    //   wts    : host float [M][top_k]
    //   experts: host pointers to layer NVFP4 experts (w13, w13_scale, factors, w2, w2_scale, w2_factor)
    //   y_out  : host FP32 [M][2048] (overwritten with weighted routed expert sum; zeroed if no active slots)
    void eval_decode(const std::uint16_t* x_bf16, std::int32_t M, const std::int32_t* idx,
                     const float* wts, const Nvfp4Experts& experts, float* y_out,
                     std::int32_t top_k = dims::kTopK);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwengine::kernels
