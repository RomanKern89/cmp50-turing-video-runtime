// Слитные поэлементные ядра для Cmp50QwenSafe: каждое заменяет цепочку поэлементных операций torch одним проходом по памяти.
// Порядок действий и каждое округление — как в цепочке torch, поэтому ответ тот же бит в бит.
// Собирать с -fmad=false: компилятор не имеет права сам слить умножение со сложением. Где torch считает слитно, стоит явное fmaf:
//   * torch.addcmul с множителем 1: в torch 2.11 — fma(z, c, y) (DeviceAddCmulCdiv.cuh), в torch 2.5 — y + round(z * c).
//     Что делает torch этого процесса, узел узнаёт пробой и передаёт флагом fma;
//   * GELU (tanh): x + 0.044715 * x^3 в ActivationGeluKernel.cu собран слитным.
// Максимум модуля — целочисленный максимум битов |x|: для неотрицательных float порядок тот же, inf больше всех чисел, NaN больше inf,
// то есть ни inf, ни NaN потеряться не могут. Ячейки максимумов перед запуском обязаны быть нулевыми.
// 256 потоков, поток берёт по 4 соседних значения, блок — 16 строк по 1024 значения.
typedef unsigned short u16;
typedef unsigned int u32;

#define NT 256
#define ROWS 16

static __device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
static __device__ __forceinline__ u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
static __device__ __forceinline__ u32 bits(float f) { union { float f; u32 u; } v; v.f = f; return v.u; }
static __device__ __forceinline__ u32 absbits(float f) { return bits(f) & 0x7FFFFFFFu; }
// возрастающий ключ для максимума со знаком; NaN любого знака — наибольший
static __device__ __forceinline__ u32 key(float f) {
  const u32 u = bits(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFC00000u;
  return u >> 31 ? ~u : u | 0x80000000u;
}
static __device__ __forceinline__ u32 umax(u32 a, u32 b) { return a > b ? a : b; }
static __device__ __forceinline__ void merge(u32 m, u32* cell) {
  for (int d = 16; d; d >>= 1) m = umax(m, __shfl_xor_sync(0xFFFFFFFFu, m, d));
  if (!(threadIdx.x & 31)) atomicMax(cell, m);
}

static __device__ __forceinline__ void load(const u16* p, u32 i, u32 k, float* v) {
  if (k == 4) { const ushort4 t = *(const ushort4*)(p + i); v[0] = h2f(t.x); v[1] = h2f(t.y); v[2] = h2f(t.z); v[3] = h2f(t.w); }
  else for (u32 j = 0; j < k; ++j) v[j] = h2f(p[i + j]);
}
static __device__ __forceinline__ void load(const float* p, u32 i, u32 k, float* v) {
  if (k == 4) { const float4 t = *(const float4*)(p + i); v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w; }
  else for (u32 j = 0; j < k; ++j) v[j] = p[i + j];
}
static __device__ __forceinline__ void save(u16* p, u32 i, u32 k, const float* v) {
  if (k == 4) { ushort4 t; t.x = f2h(v[0]); t.y = f2h(v[1]); t.z = f2h(v[2]); t.w = f2h(v[3]); *(ushort4*)(p + i) = t; }
  else for (u32 j = 0; j < k; ++j) p[i + j] = f2h(v[j]);
}
static __device__ __forceinline__ void save(float* p, u32 i, u32 k, const float* v) {
  if (k == 4) { float4 t; t.x = v[0]; t.y = v[1]; t.z = v[2]; t.w = v[3]; *(float4*)(p + i) = t; }
  else for (u32 j = 0; j < k; ++j) p[i + j] = v[j];
}
// числа по последней оси (D штук) для значений i..i+k-1; при D, кратном 4, группа не пересекает границу строки
static __device__ __forceinline__ void axis(const float* p, u32 i, u32 k, u32 D, float* v) {
  if (D & 3) for (u32 j = 0; j < k; ++j) v[j] = p[(i + j) % D];
  else load(p, i % D, 4, v);
}

#define GROUPS(i, k)                                                                        \
  for (u32 r_ = 0, i, k; r_ < ROWS; ++r_)                                                   \
    if ((i = ((blockIdx.x * ROWS + r_) * NT + threadIdx.x) * 4) < n && (k = n - i < 4 ? n - i : 4))

template <class T> static __device__ __forceinline__ void absmax(const T* x, u32* top, u32 n) {
  u32 m = 0;
  GROUPS(i, k) {
    float v[4];
    load(x, i, k, v);
    for (u32 j = 0; j < k; ++j) m = umax(m, absbits(v[j]));
  }
  merge(m, top);
}
// E2: максимум модуля
extern "C" __global__ void el_absmax_f32(const float* x, u32* top, u32 n) { absmax(x, top, n); }
extern "C" __global__ void el_absmax_f16(const u16* x, u32* top, u32 n) { absmax(x, top, n); }

// (y + c z): y, z — fp16; z и c могут отсутствовать
static __device__ __forceinline__ void sum(const u16* y, const u16* z, const float* c, u32 i, u32 k, u32 D, u32 fma, float* v) {
  load(y, i, k, v);
  if (!z) return;
  float a[4], q[4];
  load(z, i, k, a);
  axis(c, i, k, D, q);
  for (u32 j = 0; j < k; ++j) v[j] = fma ? fmaf(a[j], q[j], v[j]) : v[j] + a[j] * q[j];
}
// E2 для выхода fc1: максимум модуля и (ключом) максимум со знаком суммы y + c z
extern "C" __global__ void el_maxes(const u16* y, const u16* z, const float* c, u32* top, u32* hi, u32 n, u32 D, u32 fma) {
  u32 m = 0, h = 0;
  GROUPS(i, k) {
    float v[4];
    sum(y, z, c, i, k, D, fma, v);
    for (u32 j = 0; j < k; ++j) { m = umax(m, absbits(v[j])); h = umax(h, key(v[j])); }
  }
  merge(m, top);
  merge(h, hi);
}

// E1 и E5: ((x - mean) / s) -> fp16, попутно максимум модуля результата. mean: [группы, D], группа — N строк; mean, s, top необязательны
extern "C" __global__ void el_cast(const float* x, const float* mean, const float* s, u16* out, u32* top, u32 n, u32 D, u32 ND) {
  const float r = s ? 1.0f / *s : 1.0f;                       // s — степень двойки: 1/s точно
  u32 m = 0;
  GROUPS(i, k) {
    float v[4];
    load(x, i, k, v);
    if (mean) {
      float a[4];
      if (D & 3) for (u32 j = 0; j < k; ++j) a[j] = mean[(i + j) / ND * D + (i + j) % D];
      else load(mean + i / ND * D, i % D, 4, a);
      for (u32 j = 0; j < k; ++j) v[j] = v[j] - a[j];
    }
    if (s) for (u32 j = 0; j < k; ++j) v[j] = v[j] * r;
    save(out, i, k, v);
    if (top) for (u32 j = 0; j < k; ++j) m = umax(m, absbits(h2f(f2h(v[j]))));
  }
  if (top) merge(m, top);
}

// E3: (y + c z) * s + b -> fp32, попутно максимум модуля y + c z
extern "C" __global__ void el_out(const u16* y, const u16* z, const float* c, const float* s, const float* b, float* out, u32* top,
                                  u32 n, u32 D, u32 fma) {
  const float f = *s;
  u32 m = 0;
  GROUPS(i, k) {
    float v[4], a[4];
    sum(y, z, c, i, k, D, fma, v);
    if (b) axis(b, i, k, D, a);
    for (u32 j = 0; j < k; ++j) {
      m = umax(m, absbits(v[j]));
      v[j] = v[j] * f;
      if (b) v[j] = v[j] + a[j];
    }
    save(out, i, k, v);
  }
  merge(m, top);
}

// GELU (tanh) как в ActivationGeluKernel.cu
static __device__ __forceinline__ float gelu(float x) {
  const float kBeta = (float)(1.41421356237309504880 * 1.12837916709551257390 * 0.5), kKappa = 0.044715f;
  const float cube = x * x * x;
  const float inner = kBeta * fmaf(kKappa, cube, x);
  return 0.5f * x * (1.0f + tanhf(inner));
}
// E4: gelu((y + c z) * s + b) / pre -> fp16. out может совпадать с y
extern "C" __global__ void el_gelu(const u16* y, const u16* z, const float* c, const float* s, const float* b, const float* pre, u16* out,
                                   u32 n, u32 D, u32 fma) {
  const float f = *s, r = 1.0f / *pre;
  GROUPS(i, k) {
    float v[4], a[4];
    sum(y, z, c, i, k, D, fma, v);
    if (b) axis(b, i, k, D, a);
    for (u32 j = 0; j < k; ++j) {
      v[j] = v[j] * f;
      if (b) v[j] = v[j] + a[j];
      v[j] = gelu(v[j]) * r;
    }
    save(out, i, k, v);
  }
}
// только для проверок: GELU до деления и округления в fp16
extern "C" __global__ void el_gelu32(const float* x, float* out, u32 n) {
  GROUPS(i, k) {
    float v[4];
    load(x, i, k, v);
    for (u32 j = 0; j < k; ++j) v[j] = gelu(v[j]);
    save(out, i, k, v);
  }
}
