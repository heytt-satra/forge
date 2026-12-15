#pragma once
#include "ops.cuh"
namespace forge {
// Each output channel gets its own symmetric quantizer. INT4 is offset binary.
__global__ void channel_scale(const float *x, float *s, int k, int n, int q) {
  int j = blockIdx.x;
  float a = 0;
  for (int i = threadIdx.x; i < k; i += 32)
    a = fmaxf(a, fabsf(x[i * n + j]));
  a = warp_max(a);
  if (!threadIdx.x)
    s[j] = fmaxf(a / q, 1e-12f);
}
__global__ void pack8(const float *x, signed char *y, const float *s, int N,
                      int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
    y[i] = __float2int_rn(x[i] / s[i % n]);
}
__global__ void pack4(const float *x, unsigned char *y, const float *s, int N,
                      int n) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (i < N) {
    int lo = 8 + __float2int_rn(x[i] / s[i % n]);
    int hi = i + 1 < N ? 8 + __float2int_rn(x[i + 1] / s[(i + 1) % n]) : 8;
    y[i / 2] = lo | (hi << 4);
  }
}
__global__ void w8_gemm(const float *a, const signed char *b,
                        const float *scale, float *y, int m, int k, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * n)
    return;
  float v = 0;
  for (int h = 0; h < k; h++)
    v += a[i / n * k + h] * b[h * n + i % n];
  y[i] = v * scale[i % n];
}
__global__ void w4_gemm(const float *a, const unsigned char *b,
                        const float *scale, float *y, int m, int k, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * n)
    return;
  float v = 0;
  for (int h = 0; h < k; h++) {
    int j = h * n + i % n;
    v += a[i / n * k + h] * (int((b[j / 2] >> (4 * (j % 2))) & 15) - 8);
  }
  y[i] = v * scale[i % n];
}
// PTX fragment layout for one 16x8x16 tile. B is supplied column-major.
__global__ void mma_tile(const half *a, const half *b, float *c) {
  int lane = threadIdx.x, g = lane / 4, t = 2 * (lane % 4);
  auto pair = [](const half *p) {
    return *reinterpret_cast<const unsigned *>(p);
  };
  unsigned a0 = pair(a + 16 * g + t), a1 = pair(a + 16 * (g + 8) + t),
           a2 = pair(a + 16 * g + t + 8), a3 = pair(a + 16 * (g + 8) + t + 8);
  unsigned b0 = pair(b + 16 * g + t), b1 = pair(b + 16 * g + t + 8);
  float r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(r0), "+f"(r1), "+f"(r2), "+f"(r3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  c[g * 8 + t] = r0;
  c[g * 8 + t + 1] = r1;
  c[(g + 8) * 8 + t] = r2;
  c[(g + 8) * 8 + t + 1] = r3;
}
__global__ void fp16_cast(const float *x, half *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2half_rn(x[i]);
}
__global__ void transpose(const float *x, float *y, int m, int n) {
  __shared__ float tile[16][17];
  int u = threadIdx.x, v = threadIdx.y;
  int i = blockIdx.y * 16 + v, j = blockIdx.x * 16 + u;
  if (i < m && j < n)
    tile[v][u] = x[i * n + j];
  __syncthreads();
  i = blockIdx.y * 16 + u;
  j = blockIdx.x * 16 + v;
  if (i < m && j < n)
    y[j * m + i] = tile[u][v];
}
__global__ void batched_gemm(const float *a, const float *b, float *c, int m,
                             int k, int n) {
  int p = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * n)
    return;
  float z = 0;
  for (int j = 0; j < k; j++)
    z += a[(p * m + i / n) * k + j] * b[(p * k + j) * n + i % n];
  c[p * m * n + i] = z;
}
__global__ void softmax(const float *x, float *y, int n) {
  int i = blockIdx.x * n, t = threadIdx.x;
  float m = -INFINITY, s = 0;
  for (int j = t; j < n; j += 32)
    m = fmaxf(m, x[i + j]);
  m = warp_max(m);
  for (int j = t; j < n; j += 32)
    s += expf(x[i + j] - m);
  s = warp_sum(s);
  for (int j = t; j < n; j += 32)
    y[i + j] = expf(x[i + j] - m) / s;
}
__global__ void softmax_grad(const float *y, const float *g, float *dx, int n) {
  int i = blockIdx.x * n, t = threadIdx.x;
  float s = 0;
  for (int j = t; j < n; j += 32)
    s += y[i + j] * g[i + j];
  s = warp_sum(s);
  for (int j = t; j < n; j += 32)
    dx[i + j] = y[i + j] * (g[i + j] - s);
}
__global__ void layernorm(const float *x, float *y, int n) {
  int i = blockIdx.x * n, t = threadIdx.x;
  float s = 0, v = 0;
  for (int j = t; j < n; j += 32)
    s += x[i + j];
  s = warp_sum(s) / n;
  for (int j = t; j < n; j += 32) {
    float a = x[i + j] - s;
    v += a * a;
  }
  float inv = rsqrtf(warp_sum(v) / n + 1e-5f);
  for (int j = t; j < n; j += 32)
    y[i + j] = (x[i + j] - s) * inv;
}
__global__ void unscale(float *g, int *overflow, float factor, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    g[i] *= factor;
    if (!isfinite(g[i]))
      atomicExch(overflow, 1);
  }
}
__global__ void topk(const float *x, int *indices, int n, int k) {
  int base = blockIdx.x * n, t = threadIdx.x;
  for (int r = 0; r < k; r++) {
    float best = -INFINITY;
    int idx = n;
    for (int j = t; j < n; j += 32) {
      bool taken = false;
      for (int u = 0; u < r; u++)
        taken |= indices[blockIdx.x * k + u] == j;
      if (!taken && x[base + j] > best) {
        best = x[base + j];
        idx = j;
      }
    }
    float high = warp_max(best);
    if (best != high)
      idx = n;
    for (int s = 16; s; s >>= 1)
      idx = min(idx, __shfl_xor_sync(0xffffffff, idx, s));
    if (!t)
      indices[blockIdx.x * k + r] = idx;
    __syncwarp();
  }
}
} // namespace forge
