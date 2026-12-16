#pragma once
namespace forge {
constexpr int PAGE = 8;
struct Layout {
  const int *positions = nullptr;
  const int *owners = nullptr;
  const int *tables = nullptr;
  int pages = 0;
  __device__ int token(int row, int col) const {
    return tables[owners[row] * pages + col / PAGE] * PAGE + col % PAGE;
  }
};
__global__ void cache_write(Layout layout, const float *k, const float *v,
                            float *K, float *V, int n, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int row = i / width;
    int dest = layout.token(row, layout.positions[row]) * width + i % width;
    K[dest] = k[i];
    V[dest] = v[i];
  }
}
} // namespace forge
