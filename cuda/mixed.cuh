#pragma once
#include "ops.cuh"
#include <cuda_bf16.h>
namespace forge {
enum class Precision { FP32, FP16, BF16 };
template <bool BF>
__device__ __forceinline__ unsigned pair16(float lo, float hi) {
  if constexpr (BF)
    return __bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
  else
    return __half_as_ushort(__float2half_rn(lo)) |
           (unsigned(__half_as_ushort(__float2half_rn(hi))) << 16);
}
// One warp owns a 16x8 output tile. Pack the exact fragment layout directly
// from FP32 master tensors, and accumulate all K slices in FP32 registers.
template <bool TA, bool TB, bool BF>
__global__ void tensor_projection(const float *a, const float *b, float *c,
                                  int m, int k, int n) {
  int l = threadIdx.x, g = l / 4, t = (l % 4) * 2;
  int row = 16 * blockIdx.y + g, col = 8 * blockIdx.x + g;
  float r[4] = {};
  for (int h = 0; h < k; h += 16) {
    unsigned ax[4], bx[2];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int i = row + 8 * (j % 2), z = h + t + 8 * (j / 2),
          idx = TA ? z * m + i : i * k + z;
      ax[j] = pair16<BF>(a[idx], a[idx + (TA ? m : 1)]);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      int z = h + t + 8 * j, idx = TB ? col * k + z : z * n + col;
      bx[j] = pair16<BF>(b[idx], b[idx + (TB ? 1 : n)]);
    }
#define FORGE_MMA(TYPE)                                                        \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." TYPE "." TYPE ".f32 "  \
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"            \
               : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])                \
               : "r"(ax[0]), "r"(ax[1]), "r"(ax[2]), "r"(ax[3]), "r"(bx[0]),   \
                 "r"(bx[1]))
    if constexpr (BF) {
      FORGE_MMA("bf16");
    } else {
      FORGE_MMA("f16");
    }
#undef FORGE_MMA
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int z = (row + 8 * (j / 2)) * n + 8 * blockIdx.x + t + j % 2;
    if constexpr (TA || TB)
      c[z] += r[j];
    else
      c[z] = r[j];
  }
}
template <bool TA, bool TB>
inline void mixed_project(Precision fmt, const float *a, const float *b,
                          float *out, int m, int k, int n) {
  dim3 grid(n / 8, m / 16);
  if (fmt == Precision::FP16)
    tensor_projection<TA, TB, false><<<grid, 32>>>(a, b, out, m, k, n);
  else
    tensor_projection<TA, TB, true><<<grid, 32>>>(a, b, out, m, k, n);
}
} // namespace forge
