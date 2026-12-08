// TVE K1 - Turing (sm_75) implicit-GEMM 3x3 convolution for the SeedVR2 VAE on CMP 50HX.
//
// out[z][m][n] = bias[n] + res[z][m][n]
//              + sum_{f<KT} sum_{dy,dx<3} sum_{c<C} in_f[z][(y+dy)*Wp + (x+dx)][c] * w[n][f][dy][dx][c]
// m = y*W + x over one output frame (H x W); every input frame is already zero padded (Hp = H+2, Wp = W+2),
// NHWC fp16 (a channels_last_3d frame window); w is the channels_last_3d filter [N][KT][3][3][C]; stride 1.
// The KT temporal taps come from up to three separate frame pointers (the causal cache frames and the new frame),
// so a 3x3x3 causal conv is ONE GEMM with K = KT*9*C instead of three convs plus two adds.
//
// Tensor cores: mma.sync m16n8k8 f16 x f16 -> f32 (FP32 accumulation, full rate on the unlocked CMP 50HX).
// Block 128x128x32, 4 warps (2x2, warp tile 64x64), two shared-memory stages fed through registers (sm_75 has no
// cp.async), ldmatrix.x4 with an XOR swizzle (conflict-free stores and loads), bias + residual in the epilogue,
// single fp16 rounding. Requirements (host checks): C % 32 == 0, N % 128 == 0, all frame offsets < 2^31 elements.
#include <cuda_fp16.h>
#include <stdint.h>

#define BM 128
#define BN 128
#define BK 32
#define NT 128

struct ConvParams {
    const __half* in0;   // frame for temporal tap 0 (oldest)
    const __half* in1;   // tap 1 (KT >= 2)
    const __half* in2;   // tap 2 (KT == 3)
    const __half* w;     // [N][KT*9*C]
    const __half* bias;  // [N] or null
    const __half* res;   // [Z][M][N] or null
    __half* out;         // [Z][M][N]
    long long in_zstride;   // elements added to every frame pointer per output frame z
    long long out_zstride;  // elements per output frame (M*N)
    int H, W, Wp, C, N, KT, M;
    int raster;  // 0: blockIdx.x walks output channels (A reused in L2); 1: blockIdx.x walks pixels (B reused in L2)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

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

extern "C" __global__ void __launch_bounds__(NT, 2) tve_conv3x3(const ConvParams p) {
    // [stage][row*4 + swizzled 16-byte chunk]
    __shared__ __align__(128) uint4 sA[2][BM * 4];
    __shared__ __align__(128) uint4 sB[2][BN * 4];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int wm = wid >> 1;  // warp row (64 output pixels)
    const int wn = wid & 1;   // warp col (64 output channels)

    const int n0 = (p.raster ? blockIdx.y : blockIdx.x) * BN;
    const int m0 = (p.raster ? blockIdx.x : blockIdx.y) * BM;
    const long long z = blockIdx.z;

    // ---- global -> register loaders: chunk = tid&3 (8 channels), rows row0 + 32j
    const int chunk = tid & 3;
    const int row0 = tid >> 2;
    const int sw = chunk ^ ((row0 >> 1) & 3);  // (row0+32j)>>1 & 3 == row0>>1 & 3
    int abase[4], bbase[4];
    const int Ktot = p.KT * 9 * p.C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int m = m0 + row0 + 32 * j;
        m = m < p.M ? m : p.M - 1;  // tail rows load a valid pixel, their results are not stored
        const int y = m / p.W, x = m - (m / p.W) * p.W;
        abase[j] = (y * p.Wp + x) * p.C + chunk * 8;
        bbase[j] = (n0 + row0 + 32 * j) * Ktot + chunk * 8;
    }
    const long long zoff = z * p.in_zstride;
    const __half* frame0 = p.in0 + zoff;

    // K order: frame f -> 32-channel slice c0 -> 9 spatial taps (t9) innermost. The 9 taps of one slice read the same
    // three input rows, so they come from L1 eight times out of nine; walking all C channels per tap instead (v1) made
    // every tap re-fetch its rows from L2, and with three frames the blocks in flight outgrew the 6 MB L2 (3x3x3 512ch
    // at 360x640: 28 TFLOPS vs 62 for one frame).
    const int ntiles = p.KT * 9 * (p.C / BK);
    int f = 0, c0 = 0, t9 = 0, tapoff = 0;
    const __half* fp = frame0;

    uint4 ra[4], rb[4];
    auto gload = [&](int) {
        const int aoff = tapoff + c0;
        const int koff = (f * 9 + t9) * p.C + c0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ra[j] = __ldg(reinterpret_cast<const uint4*>(fp + abase[j] + aoff));
            rb[j] = __ldg(reinterpret_cast<const uint4*>(p.w + bbase[j] + koff));
        }
    };
    auto sstore = [&](int s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[s][(row0 + 32 * j) * 4 + sw] = ra[j];
            sB[s][(row0 + 32 * j) * 4 + sw] = rb[j];
        }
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

    gload(0);
    sstore(0);
    __syncthreads();

    for (int kt = 0; kt < ntiles; ++kt) {
        const int s = kt & 1;
        const bool more = kt + 1 < ntiles;
        if (more) {
            advance();
            gload(kt + 1);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t b[4][4];
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int row = wn * 64 + np * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                const int ch = kk * 2 + ((lane >> 3) & 1);
                ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                        smem_u32(&sB[s][row * 4 + (ch ^ ((row >> 1) & 3))]));
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = wm * 64 + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                const int ch = kk * 2 + (lane >> 4);
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, smem_u32(&sA[s][row * 4 + (ch ^ ((row >> 1) & 3))]));
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int np = nt >> 1, hi = (nt & 1) * 2;
                    mma1688(acc[mt][nt], a0, a1, b[np][hi]);
                    mma1688(acc[mt][nt], a2, a3, b[np][hi + 1]);
                }
            }
        }
        if (more) sstore(s ^ 1);
        __syncthreads();
    }

    // ---- epilogue: + bias + residual, one rounding to fp16
    __half* outz = p.out + z * p.out_zstride;
    const __half* resz = p.res ? p.res + z * p.out_zstride : nullptr;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int n = n0 + wn * 64 + nt * 8 + (lane & 3) * 2;
        float b0 = 0.f, b1 = 0.f;
        if (p.bias) {
            const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(p.bias + n));
            b0 = bf.x;
            b1 = bf.y;
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + wm * 64 + mt * 16 + (lane >> 2) + h * 8;
                if (m < p.M) {
                    float v0 = acc[mt][nt][h * 2] + b0, v1 = acc[mt][nt][h * 2 + 1] + b1;
                    const long long o = (long long)m * p.N + n;
                    if (resz) {
                        const float2 r = __half22float2(*reinterpret_cast<const __half2*>(resz + o));
                        v0 += r.x;
                        v1 += r.y;
                    }
                    *reinterpret_cast<__half2*>(outz + o) = __floats2half2_rn(v0, v1);
                }
            }
        }
    }
}
