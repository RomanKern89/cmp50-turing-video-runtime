// TVE v6 (RT6, 2026-12-08) - Turing (sm_75) implicit-GEMM convolutions for the SeedVR2 VAE on CMP 50HX.
// Own copy, derived from tve_conv_v5.cu (md5 a94551f5, k1v1 zone - not edited). Two kernel families:
//
//  tve6h_conv3x3[_e]  K-3 "halo tile": the v5 conv (3x3 spatial x KT temporal taps, stride 1, K-2 filter table) with the
//      block's 128 output pixels as an 8 x 16 rectangle instead of 128 pixels of one row. Per 32-channel slice of a frame
//      the block loads the 10 x 18 pixel halo ONCE into shared memory (11.25 KB) and the nine taps read it through
//      ldmatrix at shifted addresses; v5 loaded the 8 KB A tile from global (L1/L2) for every tap. Global A traffic per
//      slice: 9 x 8 KB -> 11.25 KB. K order (frame -> 32-channel slice -> 9 taps), B tiles, MMA order (K-1 two passes)
//      and epilogue arithmetic are v5's, so every accumulator sees the same products in the same order: the output is
//      expected bit-identical to tve5_conv3x3[_e] with the same table (GPU gate: torch.equal on the 10 bench shapes and
//      the ragged ones; a pixel's MMA row position changes, which is irrelevant only if the tensor core's per-element
//      adder tree does not depend on the row - that is what the gate checks).
//  tve6u_up2x  RT6/V2 folded Upsample3D: one output phase (a, b) of the 2x upsampler as a 2x2-tap conv over the padded
//      LOW-res frames (G = 1..3 frames, composite filter table [4][N][G][C/32][4][32] fp16, border-class bias table
//      [4][4][N] fp32), output written at hi-res pixel (2y+a, 2x+b) of a channels_last_3d frame. Same block geometry
//      (8 x 16 phase pixels x 128 channels, halo 9 x 17), same loaders and MMA code as tve6h. blockIdx.x = n-block * 4 +
//      phase: the four phases of one tile share the low-res halo in L2. Math and proof: tve/rt6/up_fold.py,
//      fold_test.py; runtime tve/rt6/tve6.py, tve_upfold.py.
//
// Halo schedule (single halo buffer, keeps 2 blocks/SM: 11.25 + 2 x 8 KB B stages = 27.25 KB per block). The halo rows
// are refilled for the next slice in three groups, each loaded at the start of one iteration and stored in the same
// iteration, into ONE shared register array: at most 16 halo registers per thread are live at once, and only within an
// iteration (v5 kept 16 A-tile registers live). With KS = 3 (2 for the up kernel), taps t = dy*KS + dx:
//   G1 = rows 0 .. KS-2      last read by tap (KS-1)*KS - 1  -> next slice's rows: iteration t = (KS-1)*KS, stored at
//                            its end (no warp reads them in that iteration; the barrier before it closed the last read)
//   G2 = rows KS-1 .. 7      read up to the last tap        -> iteration t = NTAP-1, stored after its barrier, followed
//                            by ONE extra barrier per slice
//   G3 = rows 8 .. 8+KS-2    first read by tap KS            -> iteration t = 0 of the new slice, stored at its end
// Ragged edges (H % 8, W % 16): halo pixels beyond the padded frame are clamped to its last row/column; they feed only
// output pixels that are not stored (a stored pixel reads padded rows <= H+1, columns <= W+1).
// Requirements (host checks, tve6.py): C % 32 == 0, N % 128 == 0, frame offsets < 2^31 elements, 16-byte alignment.
#include <cuda_fp16.h>
#include <stdint.h>

#define BN 128
#define BK 32
#define STG_LD 72
#define TH 8
#define TW 16

struct ConvParams6 {     // tve.py ConvParams (v5) + btab + tiles_x
    const __half* in0;   // frame for temporal tap / low-res frame 0
    const __half* in1;
    const __half* in2;
    const __half* w;     // tve6h: K-walk table [N][KT][C/32][9][32]; tve6u: [4][N][G][C/32][4][32]
    const __half* bias;  // tve6h: [N] fp16 or null
    const __half* res;   // tve6h: [Z][M][N] or null
    __half* out;         // tve6h: [Z][M][N]; tve6u: one hi-res frame [2H][2W][N]
    long long in_zstride;
    long long out_zstride;
    int H, W, Wp, C, N, KT, M;   // H, W: output pixels of the conv / of one phase (= low-res frame); KT: taps / G
    int raster;                  // tve6h only: 0 blockIdx.x walks n-blocks, 1 walks pixel tiles
    const float* btab;           // tve6u: [4][4][N] fp32, class = edge_row*2 + edge_col
    int tiles_x;                 // ceil(W / 16)
    int pad_;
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

// halo group: chunks q in [Q0, Q1) of the HR x HC x 4 chunk grid, thread tid takes q = Q0 + tid + 128 j
template <int Q0, int Q1>
struct HGroup {
    static constexpr int S = (Q1 - Q0 + 127) / 128;
};

template <int KS, int EPI, int UP>
__device__ __forceinline__ void conv6_body(const ConvParams6& p) {
    constexpr int NTAP = KS * KS;
    constexpr int HR = TH + KS - 1, HC = TW + KS - 1;
    constexpr int QG1 = 0, QG2 = (KS - 1) * HC * 4, QG3 = TH * HC * 4, QEND = HR * HC * 4;
    constexpr int S1 = HGroup<QG1, QG2>::S, S2 = HGroup<QG2, QG3>::S, S3 = HGroup<QG3, QEND>::S;
    constexpr int G1_T = (KS - 1) * KS;   // iteration (tap) that refills G1 of the next slice
    static_assert(S2 <= 4 && S1 <= 4 && S3 <= 4, "halo groups exceed the register budget");
    static_assert(G1_T > 0 && G1_T < NTAP - 1, "halo schedule");

    // B stages first (as v5: stage s at sB + s*BN*4), the halo after them; the staged epilogue reuses the front.
    __shared__ __align__(128) uint4 smem[2 * BN * 4 + HR * HC * 4];
    static_assert(!EPI || 4 * 16 * STG_LD * 4 <= (int)sizeof(smem), "staging does not fit");
    uint4* sB = smem;
    uint4* sH = smem + 2 * BN * 4;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int wm = wid >> 1;  // warp row: tile rows 4*wm .. 4*wm+3
    const int wn = wid & 1;   // warp col: 64 output channels

    int nblk, tile, ph = 0;
    if (UP) {
        ph = blockIdx.x & 3;
        nblk = blockIdx.x >> 2;
        tile = blockIdx.y;
    } else {
        nblk = p.raster ? blockIdx.y : blockIdx.x;
        tile = p.raster ? blockIdx.x : blockIdx.y;
    }
    const int n0 = nblk * BN;
    const int ty0 = (tile / p.tiles_x) * TH;
    const int tx0 = (tile - (tile / p.tiles_x) * p.tiles_x) * TW;
    const int pa = ph >> 1, pb = ph & 1;
    const int oy = ty0 + (UP ? pa : 0), ox = tx0 + (UP ? pb : 0);   // halo origin in the padded frame
    const long long z = blockIdx.z;
    const int Hp = p.H + 2;

    // ---- loaders
    const int chunk = tid & 3;
    const int row0 = tid >> 2;
    const int sw = chunk ^ ((row0 >> 1) & 3);
    const int CS = p.C / BK;                      // slices per frame
    const int Ktot = p.KT * NTAP * p.C;
    const __half* wbase = p.w + (UP ? (long long)ph * p.N * Ktot : 0LL);
    int bbase[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) bbase[j] = (n0 + row0 + 32 * j) * Ktot + chunk * 8;
    const long long zoff = z * p.in_zstride;

    // global element offset of halo chunk q within a slice (clamped pixel); computed when a group is loaded (3 of NTAP
    // iterations) instead of being kept in registers
    auto hoff = [&](int q) {
        const int hp = q >> 2, c = q & 3;
        const int hy = hp / HC, hx = hp - (hp / HC) * HC;
        const int gy = min(oy + hy, Hp - 1), gx = min(ox + hx, p.Wp - 1);
        return (gy * p.Wp + gx) * p.C + c * 8;
    };

    auto slice_ptr = [&](int s) {   // first element of 32-channel slice s (frame-major) of this output frame
        const int f = s / CS;
        const int c0 = (s - f * CS) * BK;
        return (f == 0 ? p.in0 : (f == 1 ? p.in1 : p.in2)) + zoff + c0;
    };
    auto hstore = [&](int q, const uint4& v) {
        const int hp = q >> 2, c = q & 3;
        sH[hp * 4 + (c ^ ((hp >> 1) & 3))] = v;
    };

    uint4 hreg[4], rb[4];
    // group g (1..3) of slice pointer sp -> hreg; the predicates and offsets are compile-time per slot
    auto hload = [&](int g, const __half* sp) {
        if (g == 1) {
#pragma unroll
            for (int j = 0; j < S1; ++j)
                if (QG1 + tid + 128 * j < QG2) hreg[j] = __ldg(reinterpret_cast<const uint4*>(sp + hoff(QG1 + tid + 128 * j)));
        } else if (g == 2) {
#pragma unroll
            for (int j = 0; j < S2; ++j)
                if (QG2 + tid + 128 * j < QG3) hreg[j] = __ldg(reinterpret_cast<const uint4*>(sp + hoff(QG2 + tid + 128 * j)));
        } else {
#pragma unroll
            for (int j = 0; j < S3; ++j)
                if (QG3 + tid + 128 * j < QEND) hreg[j] = __ldg(reinterpret_cast<const uint4*>(sp + hoff(QG3 + tid + 128 * j)));
        }
    };
    auto hsave = [&](int g) {
        if (g == 1) {
#pragma unroll
            for (int j = 0; j < S1; ++j)
                if (QG1 + tid + 128 * j < QG2) hstore(QG1 + tid + 128 * j, hreg[j]);
        } else if (g == 2) {
#pragma unroll
            for (int j = 0; j < S2; ++j)
                if (QG2 + tid + 128 * j < QG3) hstore(QG2 + tid + 128 * j, hreg[j]);
        } else {
#pragma unroll
            for (int j = 0; j < S3; ++j)
                if (QG3 + tid + 128 * j < QEND) hstore(QG3 + tid + 128 * j, hreg[j]);
        }
    };
    int koff = 0;
    auto bload = [&]() {
#pragma unroll
        for (int j = 0; j < 4; ++j) rb[j] = __ldg(reinterpret_cast<const uint4*>(wbase + bbase[j] + koff));
    };
    auto bstore = [&](int s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) sB[s * BN * 4 + (row0 + 32 * j) * 4 + sw] = rb[j];
    };

    float acc[4][8][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

    // ---- prologue: slice 0's whole halo (group by group: at most 4 halo registers live) and B tile 0
    {
        const __half* sp = slice_ptr(0);
#pragma unroll 1
        for (int g = 1; g <= 3; ++g) {
            hload(g, sp);
            hsave(g);
        }
        bload();
        bstore(0);
    }
    __syncthreads();

    const int nslices = p.KT * CS;
    const int ntiles = nslices * NTAP;
    // per-thread ldmatrix row provider for A: tile column lx, chunk half lch
    const int lx = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int lch = lane >> 4;
    const uint32_t sH_u32 = smem_u32(sH);
    int tc = 0, sc = 0;   // current tile: tap, slice

    for (int kt = 0; kt < ntiles; ++kt) {
        const int s = kt & 1;
        const bool more = kt + 1 < ntiles;
        const bool next_slice = sc + 1 < nslices;
        if (more) {
            koff += BK;
            bload();
        }
        // halo refill group of this iteration (mutually exclusive by tap): 1, 2 = next slice, 3 = this slice
        const int grp = (tc == G1_T && next_slice) ? 1 : (tc == NTAP - 1 && next_slice) ? 2 : (tc == 0 && sc > 0) ? 3 : 0;
        if (grp) hload(grp, slice_ptr(grp == 3 ? sc : sc + 1));

        const int dy = tc / KS, dx = tc - (tc / KS) * KS;
        const int hpb = (wm * 4 + dy) * HC + lx + dx;
        const uint4* sBs = sB + s * BN * 4;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t b[4][4];
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int row = wn * 64 + np * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
                const int ch = kk * 2 + ((lane >> 3) & 1);
                ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3], smem_u32(&sBs[row * 4 + (ch ^ ((row >> 1) & 3))]));
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int hp = hpb + mt * HC;
                const int ch = kk * 2 + lch;
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, sH_u32 + (uint32_t)((hp * 4 + (ch ^ ((hp >> 1) & 3))) << 4));
                // K-1 order (v5): all 8 accumulators of the row block get k 0-7, then all get k 8-15
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) mma1688(acc[mt][nt], a0, a1, b[nt >> 1][(nt & 1) * 2]);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) mma1688(acc[mt][nt], a2, a3, b[nt >> 1][(nt & 1) * 2 + 1]);
            }
        }
        if (grp == 1 || grp == 3) hsave(grp);  // G1: last read by an earlier tap; G3: first read by tap KS
        if (more) bstore(s ^ 1);
        __syncthreads();
        if (grp == 2) {                         // rows KS-1..7: read up to this slice's last tap
            hsave(2);
            __syncthreads();
        }
        if (++tc == NTAP) {
            tc = 0;
            ++sc;
        }
    }

    // ---- epilogue. Accumulator row r of m-tile mt = tile pixel (wm*4 + mt, r).
    const int edge_y = pa ? p.H - 1 : 0, edge_x = pb ? p.W - 1 : 0;   // tve6u border classes
    if (!EPI && !UP) {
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
                const int y = ty0 + wm * 4 + mt;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int x = tx0 + (lane >> 2) + h * 8;
                    if (y < p.H && x < p.W) {
                        float v0 = acc[mt][nt][h * 2] + b0, v1 = acc[mt][nt][h * 2 + 1] + b1;
                        const long long o = (long long)(y * p.W + x) * p.N + n;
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
    } else {
        // staged (v5 "e"): the main loop ended with __syncthreads, so the B stages are free. Each warp parks one 16x64
        // fp32 slab (acc + bias for tve6h; acc alone for tve6u, whose bias depends on the pixel's border class), then
        // 8 lanes per row write 128 contiguous bytes; one fp16 rounding.
        __half* outz = p.out + (UP ? 0LL : z * p.out_zstride);
        const __half* resz = (!UP && p.res) ? p.res + z * p.out_zstride : nullptr;
        float* stg = reinterpret_cast<float*>(smem) + wid * (16 * STG_LD);
        float bv[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n = n0 + wn * 64 + nt * 8 + (lane & 3) * 2;
            bv[nt][0] = bv[nt][1] = 0.f;
            if (!UP && p.bias) {
                const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(p.bias + n));
                bv[nt][0] = bf.x;
                bv[nt][1] = bf.y;
            }
        }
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
                    *reinterpret_cast<float2*>(&stg[r * STG_LD + c]) =
                        make_float2(acc[mt][nt][h * 2] + bv[nt][0], acc[mt][nt][h * 2 + 1] + bv[nt][1]);
                }
            __syncwarp();
            const int y = ty0 + wm * 4 + mt;
#pragma unroll
            for (int ps = 0; ps < 4; ++ps) {
                const int r = ps * 4 + rr;
                const int x = tx0 + r;
                if (y < p.H && x < p.W) {
                    const float4 lo = *reinterpret_cast<const float4*>(&stg[r * STG_LD + cc]);
                    const float4 hi = *reinterpret_cast<const float4*>(&stg[r * STG_LD + cc + 4]);
                    float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    long long o;
                    if (UP) {
                        const int cls = (y == edge_y ? 2 : 0) + (x == edge_x ? 1 : 0);
                        const float* bt = p.btab + (ph * 4 + cls) * p.N + nw;
                        const float4 b_lo = __ldg(reinterpret_cast<const float4*>(bt));
                        const float4 b_hi = __ldg(reinterpret_cast<const float4*>(bt + 4));
                        v[0] += b_lo.x; v[1] += b_lo.y; v[2] += b_lo.z; v[3] += b_lo.w;
                        v[4] += b_hi.x; v[5] += b_hi.y; v[6] += b_hi.z; v[7] += b_hi.w;
                        o = ((long long)(2 * y + pa) * (2 * p.W) + 2 * x + pb) * p.N + nw;
                    } else {
                        o = (long long)(y * p.W + x) * p.N + nw;
                        if (resz) {
                            const uint4 rv = __ldg(reinterpret_cast<const uint4*>(resz + o));
                            const __half2* rh = reinterpret_cast<const __half2*>(&rv);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float2 f2 = __half22float2(rh[q]);
                                v[2 * q] += f2.x;
                                v[2 * q + 1] += f2.y;
                            }
                        }
                    }
                    uint4 ov;
                    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
                    for (int q = 0; q < 4; ++q) oh[q] = __floats2half2_rn(v[2 * q], v[2 * q + 1]);
                    *reinterpret_cast<uint4*>(outz + o) = ov;
                }
            }
            __syncwarp();
        }
    }
}

#define TVE6_KERNEL(name, ks, epi, up) \
    extern "C" __global__ void __launch_bounds__(128, 2) name(const ConvParams6 p) { conv6_body<ks, epi, up>(p); }
TVE6_KERNEL(tve6h_conv3x3, 3, 0, 0)
TVE6_KERNEL(tve6h_conv3x3_e, 3, 1, 0)
TVE6_KERNEL(tve6u_up2x, 2, 1, 1)
