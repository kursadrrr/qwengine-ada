#pragma once

// Portable bit-exact NVFP4 (OCP E2M1) <-> BF16 / FP16 / FP32 device codecs.
// - On Blackwell (sm_100+ / sm_120a): emits native hardware cvt.rn.{bf16x2.e2m1x2, satfinite.e2m1x2.f32}.
// - On Ada Lovelace (sm_89, RTX 4070 Ti Super) and older: uses branchless register-only PRMT LUTs
//   (zero memory loads, zero shared-memory/constant-cache traffic) and exact IEEE round-to-nearest-even
//   saturated E2M1 quantization, matching Blackwell hardware bit-for-bit across all 16 codes and boundaries.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace qwengine::kernels {

// Decode one packed byte (lo nibble = even elem, hi nibble = odd elem) from E2M1x2 to packed BF16x2.
// Note: Blackwell PTX ISA provides native `cvt.rn.f16x2.e2m1x2` (FP16x2) and `cvt.rn.satfinite.e2m1x2.f32`,
// not `bf16x2.e2m1x2`; the branchless 2-PRMT register LUT below is bit-exact across all 16 E2M1 codes on
// sm_80, sm_89, and sm_120a with zero memory/smem traffic.
__device__ __forceinline__ std::uint32_t nvfp4_e2m1x2_to_bf16x2(std::uint32_t byte_val) {
    // Positive E2M1 magnitudes (0..7) in BF16:
    //   0: 0x0000 (0.0)  1: 0x3F00 (0.5)  2: 0x3F80 (1.0)  3: 0x3FC0 (1.5)
    //   4: 0x4000 (2.0)  5: 0x4040 (3.0)  6: 0x4080 (4.0)  7: 0x40C0 (6.0)
    // Byte 0 of both 8-byte tables is 0x00, so selector nibble 0 injects clean zero bytes!
    const std::uint32_t m0 = byte_val & 0x07u;
    const std::uint32_t m1 = (byte_val >> 4) & 0x07u;
    const std::uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, (m0 << 4) | (m1 << 12));
    const std::uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, m0 | (m1 << 8));
    const std::uint32_t sg = ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    return hi | lo | sg;
}

// Decode 4 packed bytes (8 E2M1 values) into 4 packed BF16x2 words.
__device__ __forceinline__ void nvfp4_e2m1x8_to_bf16x2x4(std::uint32_t w, std::uint32_t (&b)[4]) {
    b[0] = nvfp4_e2m1x2_to_bf16x2(w & 0xffu);
    b[1] = nvfp4_e2m1x2_to_bf16x2((w >> 8) & 0xffu);
    b[2] = nvfp4_e2m1x2_to_bf16x2((w >> 16) & 0xffu);
    b[3] = nvfp4_e2m1x2_to_bf16x2((w >> 24) & 0xffu);
}

// Decode one packed byte (E2M1x2) into FP16x2 (__half2).
// - On Blackwell (sm_100+ / sm_120a): emits native hardware `cvt.rn.f16x2.e2m1x2`.
// - On Ada/Ampere: single-PRMT branchless register LUT (bit-exact across all 16 E2M1 codes).
__device__ __forceinline__ __half2 nvfp4_e2m1x2_to_half2(std::uint8_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    std::uint32_t u;
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.u8.u32 b0, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "}"
        : "=r"(u)
        : "r"(static_cast<std::uint32_t>(byte_val)));
    return *reinterpret_cast<const __half2*>(&u);
#else
    // Positive E2M1 magnitudes (0..7) in FP16:
    //   0: 0x0000 (0.0)  1: 0x3800 (0.5)  2: 0x3C00 (1.0)  3: 0x3E00 (1.5)
    //   4: 0x4000 (2.0)  5: 0x4200 (3.0)  6: 0x4400 (4.0)  7: 0x4600 (6.0)
    const std::uint32_t bv = static_cast<std::uint32_t>(byte_val);
    const std::uint32_t m0 = bv & 0x07u;
    const std::uint32_t m1 = (bv >> 4) & 0x07u;
    const std::uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, (m0 << 4) | (m1 << 12));
    const std::uint32_t sg = ((bv & 0x08u) << 12) | ((bv & 0x80u) << 24);
    const std::uint32_t u  = hi | sg;
    return *reinterpret_cast<const __half2*>(&u);
#endif
}

// Round-to-nearest-even saturated scalar FP32 -> E2M1 nibble (exact match to Blackwell cvt.rn.satfinite).
__device__ __forceinline__ std::uint32_t nvfp4_f32_to_e2m1_nibble(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t sign = (bits >> 28) & 0x8u;
    const float a            = fabsf(x);
    // Midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}; ties round to even code {0, 2, 4, 6}.
    std::uint32_t mag;
    if (a <= 0.25f)      mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f)  mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

// Quantize a pair of FP32 values (lo -> bits 0..3, hi -> bits 4..7) into one E2M1x2 byte.
__device__ __forceinline__ std::uint8_t nvfp4_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    std::uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(packed & 0xffu);
#else
    return static_cast<std::uint8_t>(nvfp4_f32_to_e2m1_nibble(lo) |
                                     (nvfp4_f32_to_e2m1_nibble(hi) << 4));
#endif
}

} // namespace qwengine::kernels
