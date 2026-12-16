#pragma once
#include "ops.cuh"

namespace forge {
// No edge predicates in the inner loop. Dispatch only whole 64x64x16 tiles.
// A warp loads contiguous strips. Each thread accumulates a 4 x 4 outer
// product.
__global__ void register_gemm(const float *__restrict__ a,
                              const float *__restrict__ b,
                              float *__restrict__ c, int k, int n) {
  __shared__ float as[16][65], bs[16][64];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int row = blockIdx.y * 64, col = blockIdx.x * 64;
  float sums[4][4] = {};
  for (int base = 0; base < k; base += 16) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = tid / 16 + j * 16, l = tid % 16;
      as[l][r] = a[(row + r) * k + base + l];
      int h = tid / 64 + j * 4, x = tid % 64;
      bs[h][x] = b[(base + h) * n + col + x];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      float ax[4], bx[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ax[j] = as[h][ty + j * 16];
        bx[j] = bs[h][tx + j * 16];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sums[i][j] = fmaf(ax[i], bx[j], sums[i][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      c[(row + ty + i * 16) * n + col + tx + j * 16] = sums[i][j];
  }
}
inline void project(const float *a, const float *b, float *c, int m, int k,
                    int n) {
  if (m >= 256 && n >= 256 && m % 64 == 0 && n % 64 == 0 && k % 16 == 0)
    register_gemm<<<dim3(n / 64, m / 64), dim3(16, 16)>>>(a, b, c, k, n);
  else
    gemm<false, false, false>
        <<<dim3((n + 15) / 16, (m + 15) / 16), dim3(16, 16)>>>(a, b, c, m, k,
                                                               n);
}
} // namespace forge
