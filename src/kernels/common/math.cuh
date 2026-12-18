// Modified for qwengine from cinference:src/ops/common/math.cuh @ 383e5db. See NOTICE.
#pragma once

#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace qwengine::kernels {

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// silu for a caller that rounds the result to bf16 immediately. Both halves of the accurate form
// are expensive for a value about to lose 16 mantissa bits: expf compiles to a guarded slow path
// and the divide to a Newton refinement.
//
// The exponential is folded onto the side that cannot overflow. 1 + exp(-x) exceeds 2^126 for x
// below -87.34, and __fdividef returns zero past that, so the unfolded form loses the tail; written
// this way the divisor stays in [1, 2], where __fdividef carries its documented 2 ulp.
//
// __expf rather than exp2_approx: the documented error bound belongs to the intrinsic, and folding
// the log2(e) scale in by hand would put a rounding of its own in front of it.
__device__ __forceinline__ float silu_approx(float x) {
    const float e = __expf(-fabsf(x));
    const float r = __fdividef(1.0f, 1.0f + e);
    return (x >= 0.0f ? x : x * e) * r;
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    std::uint32_t out;
    const std::uint32_t lo_bits = __float_as_uint(lo);
    const std::uint32_t hi_bits = __float_as_uint(hi);
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(hi_bits), "r"(lo_bits));
    return out;
}

__device__ __forceinline__ std::uint32_t pack_f16x2(float lo, float hi) {
    const __half2 packed = __floats2half2_rn(lo, hi);
    return load_vec<std::uint32_t>(&packed);
}

__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
    const __nv_bfloat162 source = load_vec<__nv_bfloat162>(&bits);
    const __half2 converted =
        __halves2half2(__half(__low2bfloat16(source)), __half(__high2bfloat16(source)));
    return load_vec<std::uint32_t>(&converted);
}

__device__ __forceinline__ int4 bf16x8_bits_to_f16x8_bits(int4 bits) {
    return make_int4(
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.x))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.y))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.z))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.w))));
}

__device__ __forceinline__ float2 bf16x2_to_float2(__nv_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return bf16x2_to_float2(load_vec<__nv_bfloat162>(&bits));
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    return load_vec<__half2>(&bits);
}

// Fast exact packed E4M3x2 -> BF16x2 bit conversion for pre-Ada architectures (sm_80) without
// hardware cvt.rn.f16x2.e4m3x2: branchless SIMD integer + __byte_perm LUTs matching IEEE/CUDA E4M3
// bit-for-bit across all 65,536 byte pairs.
__device__ __forceinline__ std::uint32_t e4m3x2_to_bf16x2_bits_alu(std::uint32_t packed) {
    const std::uint32_t t    = __byte_perm(packed, 0u, 0x4140u);
    const std::uint32_t sgn  = (t & 0x00800080u) << 8;
    const std::uint32_t mags = t & 0x007f007fu;
    const std::uint32_t norms = (mags << 4) + 0x3c003c00u;
    const std::uint32_t sub_sel = (mags & 7u) | (((mags >> 16) & 7u) << 8);
    const std::uint32_t sub_hi  = __byte_perm(0x3b3b3b00u, 0x3c3c3c3cu, sub_sel);
    const std::uint32_t sub_lo  = __byte_perm(0xc0800000u, 0x60402000u, sub_sel);
    const std::uint32_t subs    = __byte_perm(sub_lo, sub_hi, 0x6240u);
    const std::uint32_t ge8     = (mags + 0x00780078u) & 0x00800080u;
    const std::uint32_t mask    = (ge8 << 9) - (ge8 >> 7);
    const std::uint32_t nan_b   = (mags + 0x00010001u) & 0x00800080u;
    const std::uint32_t nan_m   = (nan_b << 9) - (nan_b >> 7);
    std::uint32_t val           = (norms & mask) | (subs & ~mask);
    val                         = (val & ~nan_m) | (0x7fc07fc0u & nan_m);
    return val | sgn;
}

__device__ __forceinline__ std::uint32_t e4m3x2_to_f16x2_bits_alu(std::uint32_t packed) {
    const std::uint32_t t       = __byte_perm(packed, 0u, 0x4140u);
    const std::uint32_t sgn     = (t & 0x00800080u) << 8;
    const std::uint32_t mags    = t & 0x007f007fu;
    const std::uint32_t norms   = (mags << 7) + 0x20002000u;
    const std::uint32_t sub_sel = (mags & 7u) | (((mags >> 16) & 7u) << 8);
    const std::uint32_t sub_hi  = __byte_perm(0x1e1c1800u, 0x23222120u, sub_sel);
    const std::uint32_t subs    = __byte_perm(0u, sub_hi, 0x6040u);
    const std::uint32_t ge8     = (mags + 0x00780078u) & 0x00800080u;
    const std::uint32_t mask    = (ge8 << 9) - (ge8 >> 7);
    const std::uint32_t nan_b   = (mags + 0x00010001u) & 0x00800080u;
    const std::uint32_t nan_m   = (nan_b << 9) - (nan_b >> 7);
    std::uint32_t val           = (norms & mask) | (subs & ~mask);
    val                         = (val & ~nan_m) | (0x7e007e00u & nan_m);
    return val | sgn;
}

__device__ __forceinline__ float2 e4m3x2_to_float2_alu(std::uint16_t storage) {
    return bf16x2_bits_to_float2(e4m3x2_to_bf16x2_bits_alu(storage));
}

} // namespace qwengine::kernels
