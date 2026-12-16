#pragma once
#include "paging.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace forge {
#define IDX int i = blockIdx.x * blockDim.x + threadIdx.x
__device__ float warp_sum(float v) {
  for (int s = 16; s; s >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, s);
  return v;
}
__device__ float warp_max(float v) {
  for (int s = 16; s; s >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, s));
  return v;
}
// Logical operands M x K and K x N. Transposes are views, never materialized.
template <bool TA, bool TB, bool ACC>
__global__ void gemm(const float *a, const float *b, float *c, int M, int K,
                     int N) {
  __shared__ float x[16][17], y[16][17];
  int u = threadIdx.x, v = threadIdx.y, r = blockIdx.y * 16 + v,
      j = blockIdx.x * 16 + u;
  float z = 0;
  for (int t = 0; t < K; t += 16) {
    int k = t + u, l = t + v;
    x[v][u] = (r < M && k < K) ? a[TA ? k * M + r : r * K + k] : 0;
    y[v][u] = (l < K && j < N) ? b[TB ? j * K + l : l * N + j] : 0;
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 16; h++)
      z = fmaf(x[v][h], y[h][u], z);
    __syncthreads();
  }
  if (r < M && j < N)
    c[r * N + j] = ACC ? c[r * N + j] + z : z;
}
__global__ void lookup(float *y, const float *w, const int *ids, int n, int d) {
  IDX;
  if (i < n)
    y[i] = w[ids[i / d] * d + i % d];
}
__global__ void lookup_back(float *dw, const float *dy, const int *ids, int n,
                            int d) {
  IDX;
  if (i < n)
    atomicAdd(dw + ids[i / d] * d + i % d, dy[i]);
}
__global__ void residual(float *y, const float *a, const float *b, int n) {
  IDX;
  if (i < n)
    y[i] = a[i] + b[i];
}
__global__ void accumulate(float *dx, const float *dy, int n) {
  IDX;
  if (i < n)
    dx[i] += dy[i];
}
__global__ void swiglu(float *y, const float *a, const float *b, int n) {
  IDX;
  if (i < n)
    y[i] = a[i] * b[i] / (1 + expf(-a[i]));
}
__global__ void swiglu_back(float *da, float *db, const float *a,
                            const float *b, const float *g, int n) {
  IDX;
  if (i < n) {
    float s = 1 / (1 + expf(-a[i]));
    da[i] += g[i] * b[i] * s * (1 + a[i] * (1 - s));
    db[i] += g[i] * a[i] * s;
  }
}
__global__ void rms(float *y, const float *x, const float *w, int d) {
  int i = blockIdx.x * d, t = threadIdx.x;
  float a = 0;
  for (int j = t; j < d; j += 32)
    a += x[i + j] * x[i + j];
  float inv = rsqrtf(warp_sum(a) / d + 1e-5f);
  for (int j = t; j < d; j += 32)
    y[i + j] = x[i + j] * inv * w[j];
}
__global__ void rms_back(float *dx, float *dw, const float *x, const float *w,
                         const float *g, int d) {
  int i = blockIdx.x * d, t = threadIdx.x;
  float a = 0, b = 0;
  for (int j = t; j < d; j += 32) {
    a += x[i + j] * x[i + j];
    b += x[i + j] * w[j] * g[i + j];
  }
  float inv = rsqrtf(warp_sum(a) / d + 1e-5f),
        proj = warp_sum(b) * inv * inv / d;
  for (int j = t; j < d; j += 32) {
    dx[i + j] += inv * (w[j] * g[i + j] - proj * x[i + j]);
    if (dw)
      atomicAdd(dw + j, g[i + j] * x[i + j] * inv);
  }
}
template <bool BACK>
__global__ void rotate(float *y, const float *x, int n, int d, int h,
                       int offset, const int *positions = nullptr) {
  IDX;
  i *= 2;
  if (i >= n)
    return;
  float angle = (positions ? positions[i / d] : offset + i / d) *
                powf(10000.f, -float(i % h) / h),
        s, c;
  sincosf(BACK ? -angle : angle, &s, &c);
  float a = x[i] * c - x[i + 1] * s, b = x[i] * s + x[i + 1] * c;
  if (BACK) {
    y[i] += a;
    y[i + 1] += b;
  } else {
    y[i] = a;
    y[i + 1] = b;
  }
}
// A warp owns a query head. Streaming softmax keeps only O(T*heads) statistics.
__global__ void attend(float *out, float *lse, const float *q, const float *k,
                       const float *v, int H, int G, int d, int start,
                       Layout layout = {}) {
  int t = blockIdx.x / H, h = blockIdx.x % H, l = threadIdx.x,
      idx = blockIdx.x * d + l;
  float qi = l < d ? q[idx] : 0, m = -INFINITY, z = 0, o = 0;
  int end = layout.positions ? layout.positions[t] : t + start;
  for (int j = 0; j <= end; j++) {
    int token = layout.positions ? layout.token(t, j) : j;
    int p = (token * G + h / (H / G)) * d + l;
    float a = warp_sum(qi * (l < d ? k[p] : 0)) * rsqrtf(float(d));
    float nm = fmaxf(m, a), r = expf(m - nm), w = expf(a - nm);
    z = z * r + w;
    o = o * r + w * (l < d ? v[p] : 0);
    m = nm;
  }
  if (l < d)
    out[idx] = o / z;
  if (!l && lse)
    lse[blockIdx.x] = m + logf(z);
}
__global__ void attend_back(float *dq, float *dk, float *dv, const float *q,
                            const float *k, const float *v, const float *y,
                            const float *g, const float *lse, int H, int G,
                            int d) {
  int t = blockIdx.x / H, h = blockIdx.x % H, l = threadIdx.x,
      i = blockIdx.x * d + l;
  float qi = l < d ? q[i] : 0, gi = l < d ? g[i] : 0,
        proj = warp_sum(gi * (l < d ? y[i] : 0)), grad = 0,
        scale = rsqrtf(float(d));
  for (int j = 0; j <= t; j++) {
    int p = (j * G + h / (H / G)) * d + l;
    float key = l < d ? k[p] : 0;
    float a = expf(warp_sum(qi * key) * scale - lse[blockIdx.x]);
    float ds = a * (warp_sum(gi * (l < d ? v[p] : 0)) - proj) * scale;
    if (l < d) {
      grad += ds * key;
      atomicAdd(dk + p, ds * qi);
      atomicAdd(dv + p, a * gi);
    }
  }
  if (l < d)
    dq[i] += grad;
}
__global__ void nll(float *losses, float *logz, const float *x,
                    const int *targets, int d) {
  int i = blockIdx.x * d, l = threadIdx.x;
  float m = -INFINITY, z = 0;
  for (int j = l; j < d; j += 32)
    m = fmaxf(m, x[i + j]);
  m = warp_max(m);
  for (int j = l; j < d; j += 32)
    z += expf(x[i + j] - m);
  z = m + logf(warp_sum(z));
  if (!l) {
    logz[blockIdx.x] = z;
    losses[blockIdx.x] = z - x[i + targets[blockIdx.x]];
  }
}
__global__ void nll_back(float *dx, const float *x, const float *logz,
                         const int *target, int n, int d, float scale) {
  IDX;
  if (i < n)
    dx[i] += scale * (expf(x[i] - logz[i / d]) - float(i % d == target[i / d]));
}
// Equal mixture of hard-label and teacher cross-entropy, temperature one.
__global__ void distill_loss(float *losses, float *gradient,
                             const float *logits, const float *teacher,
                             const int *target, const float *logz, int d,
                             float scale) {
  int row = blockIdx.x, l = threadIdx.x, start = row * d;
  float m = -INFINITY, z = 0, soft = 0;
  for (int j = l; j < d; j += 32)
    m = fmaxf(m, teacher[start + j]);
  m = warp_max(m);
  for (int j = l; j < d; j += 32)
    z += expf(teacher[start + j] - m);
  float norm = m + logf(warp_sum(z));
  for (int j = l; j < d; j += 32) {
    int i = start + j;
    float p = expf(teacher[i] - norm), logp = logits[i] - logz[row];
    gradient[i] = scale * (expf(logp) - .5f * (p + float(j == target[row])));
    soft -= p * logp;
  }
  soft = warp_sum(soft);
  if (!l)
    losses[row] = .5f * (losses[row] + soft);
}
__global__ void sum_squares(float *s, const float *g, int n) {
  IDX;
  float a = warp_sum(i < n ? g[i] * g[i] : 0);
  if (threadIdx.x % 32 == 0)
    atomicAdd(s, a);
}
__global__ void adamw(float *w, float *m, float *v, const float *g, int n,
                      float lr, float clip, float b1, float b2, float decay) {
  IDX;
  if (i < n) {
    float a = clip * g[i];
    m[i] = .9f * m[i] + .1f * a;
    v[i] = .999f * v[i] + .001f * a * a;
    w[i] -= lr * (m[i] / b1 / (sqrtf(v[i] / b2) + 1e-8f) + decay * w[i]);
  }
}
#undef IDX
} // namespace forge
