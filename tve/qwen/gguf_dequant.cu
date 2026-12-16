// Распаковка GGUF Q5_K / Q6_K / Q8_0 -> FP16 на карте, бит в бит с dequant.py из ComfyUI-GGUF.
//
// torch считает там каждое действие над fp16 через fp32 и округляет результат до fp16, поэтому порядок округлений такой:
//   Q5_K:  D = fp16(d * sc);  M = fp16(dmin * m);  w = fp16(fp16(D * q) - M)
//   Q6_K:  D = fp16(d * scale);                    w = fp16(D * (q - 32))
//   Q8_0:                                          w = fp16(d * x)
// Преобразования — ассемблером, чтобы компилятор не слил умножение с вычитанием в одно действие без промежуточного округления
// и чтобы не нужен был cuda_fp16.h: файл собирается и nvcc, и NVRTC.
// Поток (c = 0..7) берёт из каждой строки по 4 соседних значения одного блока; 256 потоков = 32 блока GGUF.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define NT 256

static __device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
static __device__ __forceinline__ u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
static __device__ __forceinline__ u32 load2(const u8* p) {   // 4 байта по чётному адресу
  return (u32)((const u16*)p)[0] | ((u32)((const u16*)p)[1] << 16);
}

extern "C" __global__ void dq_q5_k(const u8* __restrict__ in, u16* __restrict__ out, long long n) {
  const long long t = (long long)blockIdx.x * NT + threadIdx.x, b = t >> 3;
  const int c = (int)(t & 7);
  if (b >= n) return;
  const u32* p = (const u32*)(in + b * 176);                  // d, dmin, scales[12], qh[32], qs[128]
  const u32 hd = p[0], s0 = p[1], s1 = p[2], s2 = p[3], qh = p[4 + c];
  const float d = h2f((u16)hd), dmin = h2f((u16)(hd >> 16));
  out += b * 256 + c * 4;
  for (int g = 0; g < 4; ++g) {
    const u32 qs = p[12 + g * 8 + c];
    for (int hi = 0; hi < 2; ++hi) {
      const int k = 2 * g + hi, i = 8 * (k & 3);
      const u32 sc = k < 4 ? (s0 >> i) & 0x3F : ((s2 >> i) & 0x0F) | ((s0 >> (i + 2)) & 0x30);
      const u32 mn = k < 4 ? (s1 >> i) & 0x3F : ((s2 >> (i + 4)) & 0x0F) | ((s1 >> (i + 2)) & 0x30);
      const float D = h2f(f2h(d * (float)sc)), M = h2f(f2h(dmin * (float)mn));
      const u32 q = ((qs >> (4 * hi)) & 0x0F0F0F0Fu) | (((qh >> k) & 0x01010101u) << 4);
      u64 w = 0;
      for (int j = 0; j < 4; ++j)
        w |= (u64)f2h(h2f(f2h(D * (float)((q >> (8 * j)) & 0xFF))) - M) << (16 * j);
      *(u64*)(out + k * 32) = w;
    }
  }
}

extern "C" __global__ void dq_q6_k(const u8* __restrict__ in, u16* __restrict__ out, long long n) {
  const long long t = (long long)blockIdx.x * NT + threadIdx.x, b = t >> 3;
  const int c = (int)(t & 7);
  if (b >= n) return;
  const u8* p = in + b * 210;                                 // ql[128], qh[64], scales[16], d
  const float d = h2f(*(const u16*)(p + 208));
  out += b * 256 + c * 4;
  for (int i = 0; i < 2; ++i) {
    const u32 qh = load2(p + 128 + i * 32 + 4 * c);
    for (int half = 0; half < 2; ++half) {
      const u32 ql = load2(p + i * 64 + half * 32 + 4 * c);
      for (int hi = 0; hi < 2; ++hi) {
        const int r = 2 * hi + half, k = 4 * i + r;
        const float D = h2f(f2h(d * (float)(signed char)p[192 + 2 * k + (c >> 2)]));
        const u32 q = ((ql >> (4 * hi)) & 0x0F0F0F0Fu) | (((qh >> (2 * r)) & 0x03030303u) << 4);
        u64 w = 0;
        for (int j = 0; j < 4; ++j)
          w |= (u64)f2h(D * (float)((int)((q >> (8 * j)) & 0xFF) - 32)) << (16 * j);
        *(u64*)(out + k * 32) = w;
      }
    }
  }
}

extern "C" __global__ void dq_q8_0(const u8* __restrict__ in, u16* __restrict__ out, long long n) {
  const long long t = (long long)blockIdx.x * NT + threadIdx.x, b = t >> 3;
  const int c = (int)(t & 7);
  if (b >= n) return;
  const u8* p = in + b * 34;                                  // d, x[32]
  const float d = h2f(*(const u16*)p);
  const u32 x = load2(p + 2 + 4 * c);
  u64 w = 0;
  for (int j = 0; j < 4; ++j) w |= (u64)f2h(d * (float)(signed char)(x >> (8 * j))) << (16 * j);
  *(u64*)(out + b * 32 + c * 4) = w;
}
