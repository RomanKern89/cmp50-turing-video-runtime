// TVE ablation ladder (REVIEW-LEAD-2026-12-08 1.2): what limits the v4 kernel at ~60 TF. SPEED ONLY - the outputs are
// garbage by design and must never be used. Geometry = v4 variant "e" (tve_conv.cu conv_body<128, 1>): block 128 px x
// 128 ch x 32 k, 4 warps (64x64 warp tiles), 2 blocks/SM, two smem stages fed through registers, staged epilogue.
// Every rung runs the same number of MMAs on the same grid as the real conv (tve_bench5.py ladder), so
// TF = 2*N*C*KT*9*H*W / time is comparable across rungs and with the conv itself.
//
//   ladder_r0   MMAs only, operands in registers (fragments made once from threadIdx and a kernel parameter):
//               the tensor-core ceiling at the running clock, v4 MMA order (dependent pair back to back)
//   ladder_r0b  r0 with the K-1 order (dependent MMAs one warp-tile pass apart)
//   ladder_r1   r0 + ldmatrix from shared memory filled once before the loop (both stages, read alternately)
//   ladder_r2   r1 + the per-step smem store of the next stage and __syncthreads (registers loaded once)
//   ladder_r3   r2 + per-step global loads with the kernel's address arithmetic, but every address masked into one
//               fixed 16 KB area (8 KB A + 8 KB B): the cost of issuing the loads when they hit L1
//   ladder_r4a  r3 with real A addresses (B still from the fixed area): + the cost of A from L2/DRAM
//   ladder_r4b  r3 with real B addresses (A still from the fixed area): + the cost of B from L2/DRAM
//   ladder_r5   everything real = the v4 "e" kernel written through these switches (cross-check: must run at the v4
//               kernel's own speed; tve_bench5.py ladder also times the real v4 and v5 kernels next to it)
// Masking: fixed-area rungs compute off = ((real offset) & amask) + fixed offset with amask = bmask = 0 passed at run
// time, so the compiler cannot hoist the loads out of the loop; this costs 2 extra integer ops per fixed load.
#include <cuda_fp16.h>
#include <stdint.h>

#define BMT 128
#define BN 128
#define BK 32
#define STG_LD 72

struct LadderParams {  // tve.py ConvParams + two masks
    const __half* in0;
    const __half* in1;
    const __half* in2;
    const __half* w;     // v4 filter layout [N][KT*9*C]
    const __half* bias;
    const __half* res;
    __half* out;
    long long in_zstride;
    long long out_zstride;
    int H, W, Wp, C, N, KT, M;
    int raster;
    int amask, bmask;  // 0 at run time
};

enum { L_LDSM = 1, L_STS = 2, L_GLD = 4, L_AREAL = 8, L_BREAL = 16, L_KSEP = 32 };

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma1688(float* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

template <int FL>
__device__ __forceinline__ void ladder_body(const LadderParams& p) {
    constexpr int STEP = BMT / 4;
    constexpr int AJ = BMT / STEP;
    constexpr int BJ = BN / STEP;
    __shared__ __align__(128) uint4 smem[2 * BMT * 4 + 2 * BN * 4];
    uint4* sA = smem;
    uint4* sB = smem + 2 * BMT * 4;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int n0 = (p.raster ? blockIdx.y : blockIdx.x) * BN;
    const int m0 = (p.raster ? blockIdx.x : blockIdx.y) * BMT;
    const long long z = blockIdx.z;

    const int chunk = tid & 3;
    const int row0 = tid >> 2;
    const int sw = chunk ^ ((row0 >> 1) & 3);
    int abase[AJ], bbase[BJ], fix[AJ];
    const int Ktot = p.KT * 9 * p.C;
#pragma unroll
    for (int j = 0; j < AJ; ++j) {
        int m = m0 + row0 + STEP * j;
        m = m < p.M ? m : p.M - 1;
        const int y = m / p.W, x = m - (m / p.W) * p.W;
        abase[j] = (y * p.Wp + x) * p.C + chunk * 8;
        fix[j] = (row0 + STEP * j) * BK + chunk * 8;  // 128 rows x 32 halves = 8 KB at the start of in0 / w
    }
#pragma unroll
    for (int j = 0; j < BJ; ++j) bbase[j] = (n0 + row0 + STEP * j) * Ktot + chunk * 8;
    const long long zoff = z * p.in_zstride;
    const __half* frame0 = p.in0 + zoff;

    const int ntiles = p.KT * 9 * (p.C / BK);
    int f = 0, c0 = 0, t9 = 0, tapoff = 0;
    const __half* fp = frame0;

    uint4 ra[AJ], rb[BJ];
    auto gload_real = [&]() {
        const int aoff = tapoff + c0;
        const int koff = (f * 9 + t9) * p.C + c0;
#pragma unroll
        for (int j = 0; j < AJ; ++j) ra[j] = __ldg(reinterpret_cast<const uint4*>(fp + abase[j] + aoff));
#pragma unroll
        for (int j = 0; j < BJ; ++j) rb[j] = __ldg(reinterpret_cast<const uint4*>(p.w + bbase[j] + koff));
    };
    auto gload_lad = [&]() {
        const int aoff = tapoff + c0;
        const int koff = (f * 9 + t9) * p.C + c0;
#pragma unroll
        for (int j = 0; j < AJ; ++j) {
            const __half* a = (FL & L_AREAL) ? fp + abase[j] + aoff : p.in0 + (((abase[j] + aoff) & p.amask) + fix[j]);
            ra[j] = __ldg(reinterpret_cast<const uint4*>(a));
        }
#pragma unroll
        for (int j = 0; j < BJ; ++j) {
            const __half* b = (FL & L_BREAL) ? p.w + bbase[j] + koff : p.w + (((bbase[j] + koff) & p.bmask) + fix[j]);
            rb[j] = __ldg(reinterpret_cast<const uint4*>(b));
        }
    };
    auto sstore = [&](int s) {
#pragma unroll
        for (int j = 0; j < AJ; ++j) sA[s * BMT * 4 + (row0 + STEP * j) * 4 + sw] = ra[j];
#pragma unroll
        for (int j = 0; j < BJ; ++j) sB[s * BN * 4 + (row0 + STEP * j) * 4 + sw] = rb[j];
    };
    auto advance = [&]() {
        if (++t9 == 9) {
            t9 = 0;
            c0 += BK;
            if (c0 == p.C) {
                c0 = 0;
                ++f;
                fp = (f == 0 ? p.in0 : (f == 1 ? p.in1 : p.in2)) + zoff;
            }
        }
        const int dy = t9 / 3, dx = t9 - dy * 3;
        tapoff = (dy * p.Wp + dx) * p.C;
    };

    float acc[4][8][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

    // register fragments for r0/r0b: finite fp16 pairs in [1, 2), not known at compile time
    uint32_t fa[4], fb[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        fa[i] = 0x3c003c00u | ((uint32_t)(tid * 40503 + i * 977 + p.H) & 0x03ff03ffu);
#pragma unroll
        for (int k = 0; k < 4; ++k) fb[i][k] = 0x3c003c00u | ((uint32_t)(tid * 7919 + (i * 4 + k) * 613 + p.W) & 0x03ff03ffu);
    }

    gload_real();
    sstore(0);
    sstore(1);
    __syncthreads();

    for (int kt = 0; kt < ntiles; ++kt) {
        const int s = kt & 1;
        const bool more = kt + 1 < ntiles;
        if ((FL & L_GLD) && more) {
            advance();
            gload_lad();
        }
        const uint4* sAs = sA + s * BMT * 4;
        const uint4* sBs = sB + s * BN * 4;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t b[4][4];
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                if (FL & L_LDSM) {
                    const int row = wn * 64 + np * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                    const int ch = kk * 2 + ((lane >> 3) & 1);
                    ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3], smem_u32(&sBs[row * 4 + (ch ^ ((row >> 1) & 3))]));
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) b[np][k] = fb[np][k];
                }
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                uint32_t a0, a1, a2, a3;
                if (FL & L_LDSM) {
                    const int row = wm * 64 + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                    const int ch = kk * 2 + (lane >> 4);
                    ldsm_x4(a0, a1, a2, a3, smem_u32(&sAs[row * 4 + (ch ^ ((row >> 1) & 3))]));
                } else {
                    a0 = fa[0];
                    a1 = fa[1];
                    a2 = fa[2];
                    a3 = fa[3];
                }
                if (FL & L_KSEP) {
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) mma1688(acc[mt][nt], a0, a1, b[nt >> 1][(nt & 1) * 2]);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) mma1688(acc[mt][nt], a2, a3, b[nt >> 1][(nt & 1) * 2 + 1]);
                } else {
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int np = nt >> 1, hi = (nt & 1) * 2;
                        mma1688(acc[mt][nt], a0, a1, b[np][hi]);
                        mma1688(acc[mt][nt], a2, a3, b[np][hi + 1]);
                    }
                }
            }
        }
        if (FL & L_STS) {
            if (more) sstore(s ^ 1);
            __syncthreads();
        }
    }
    __syncthreads();  // r0/r1 have no barrier in the loop: the staging below reuses the stages

    // staged epilogue as v4 "e" (bias and residual ignored: speed only)
    __half* outz = p.out + z * p.out_zstride;
    float* stg = reinterpret_cast<float*>(smem) + wid * (16 * STG_LD);
    const int rr = lane >> 3;
    const int cc = (lane & 7) * 8;
    const int nw = n0 + wn * 64 + cc;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = (lane >> 2) + h * 8;
                const int c = nt * 8 + (lane & 3) * 2;
                *reinterpret_cast<float2*>(&stg[r * STG_LD + c]) = make_float2(acc[mt][nt][h * 2], acc[mt][nt][h * 2 + 1]);
            }
        __syncwarp();
#pragma unroll
        for (int ps = 0; ps < 4; ++ps) {
            const int r = ps * 4 + rr;
            const int m = m0 + wm * 64 + mt * 16 + r;
            if (m < p.M) {
                const float4 lo = *reinterpret_cast<const float4*>(&stg[r * STG_LD + cc]);
                const float4 hi = *reinterpret_cast<const float4*>(&stg[r * STG_LD + cc + 4]);
                uint4 ov;
                __half2* oh = reinterpret_cast<__half2*>(&ov);
                oh[0] = __floats2half2_rn(lo.x, lo.y);
                oh[1] = __floats2half2_rn(lo.z, lo.w);
                oh[2] = __floats2half2_rn(hi.x, hi.y);
                oh[3] = __floats2half2_rn(hi.z, hi.w);
                *reinterpret_cast<uint4*>(outz + (long long)m * p.N + nw) = ov;
            }
        }
        __syncwarp();
    }
}

#define LADDER(name, fl) \
    extern "C" __global__ void __launch_bounds__(128, 2) name(const LadderParams p) { ladder_body<fl>(p); }
LADDER(ladder_r0, 0)
LADDER(ladder_r0b, L_KSEP)
LADDER(ladder_r1, L_LDSM)
LADDER(ladder_r2, L_LDSM | L_STS)
LADDER(ladder_r3, L_LDSM | L_STS | L_GLD)
LADDER(ladder_r4a, L_LDSM | L_STS | L_GLD | L_AREAL)
LADDER(ladder_r4b, L_LDSM | L_STS | L_GLD | L_BREAL)
LADDER(ladder_r5, L_LDSM | L_STS | L_GLD | L_AREAL | L_BREAL)
