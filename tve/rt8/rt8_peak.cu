// RT8 R0 peak kernels for CMP 50HX (TU102, sm_75): tensor-core ceiling with operands in registers.
// SPEED + self-check only, no memory traffic in the loop.
//
//   rt8_imma_peak  mma.sync m8n8k16 s8*s8->s32 (SASS IMMA.8816), NC independent accumulator pairs per warp
//   rt8_hmma_peak  mma.sync m16n8k8 f16*f16->f32 (SASS HMMA.1688), NC independent accumulator quads per warp
//
// ones=1: every operand element is 1 -> after `iters` loop trips each s32 accumulator equals 16*iters (k=16), each f32
//         accumulator 8*iters (k=8). The host checks every stored value: proves the loop really issued iters*NC MMAs
//         (a skipped or hoisted MMA changes the number). ones=0: hashed operands (realistic switching activity -> power).
// One MMA = 2*8*8*16 = 2048 int ops (IMMA) or 2*16*8*8 = 2048 flops (HMMA).
#include <stdint.h>

#define NC 8

__device__ __forceinline__ uint32_t rt8_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

extern "C" __global__ void __launch_bounds__(256) rt8_imma_peak(int* __restrict__ out, int iters, unsigned seed, int ones) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t h = rt8_hash(tid * 4u + (uint32_t)i + seed * 0x9E3779B1u);
        a[i] = ones ? 0x01010101u : h;
        b[i] = ones ? 0x01010101u : rt8_hash(h ^ 0x5bd1e995u);
    }
    int c[NC][2];
#pragma unroll
    for (int j = 0; j < NC; j++) {
        c[j][0] = 0;
        c[j][1] = 0;
    }
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int j = 0; j < NC; j++) {
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                         : "+r"(c[j][0]), "+r"(c[j][1])
                         : "r"(a[j & 3]), "r"(b[(j >> 2) & 3]));
        }
    }
    int* o = out + (size_t)tid * (NC * 2);
#pragma unroll
    for (int j = 0; j < NC; j++) {
        o[2 * j] = c[j][0];
        o[2 * j + 1] = c[j][1];
    }
}

extern "C" __global__ void __launch_bounds__(256) rt8_hmma_peak(float* __restrict__ out, int iters, unsigned seed, int ones) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t a[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t h = rt8_hash(tid * 4u + (uint32_t)i + seed * 0x9E3779B1u);
        // two halves with |x| < 2^-5: sign bit, exponent 0x0C..0x0F (2^-3..2^0 * 2^-?), random mantissa
        uint32_t lo = (h & 0x83FFu) | 0x2400u;
        uint32_t hi = ((h >> 16) & 0x83FFu) | 0x2400u;
        a[i] = ones ? 0x3C003C00u : (lo | (hi << 16));
        uint32_t g = rt8_hash(h ^ 0x5bd1e995u);
        b[i] = ones ? 0x3C003C00u : (((g & 0x83FFu) | 0x2400u) | ((((g >> 16) & 0x83FFu) | 0x2400u) << 16));
    }
    float c[NC][4];
#pragma unroll
    for (int j = 0; j < NC; j++) {
        c[j][0] = 0.f;
        c[j][1] = 0.f;
        c[j][2] = 0.f;
        c[j][3] = 0.f;
    }
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int j = 0; j < NC; j++) {
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                : "r"(a[j & 3]), "r"(a[(j + 1) & 3]), "r"(b[(j >> 1) & 3]));
        }
    }
    float* o = out + (size_t)tid * (NC * 4);
#pragma unroll
    for (int j = 0; j < NC; j++) {
        o[4 * j] = c[j][0];
        o[4 * j + 1] = c[j][1];
        o[4 * j + 2] = c[j][2];
        o[4 * j + 3] = c[j][3];
    }
}
