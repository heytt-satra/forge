#include "../cuda/precision.cuh"
#include "../runtime/pool.cuh"
using namespace forge;
void near(float a, float b) {
  if (!std::isfinite(a) || fabsf(a - b) > 1e-4f)
    throw std::runtime_error("primitive mismatch " + std::to_string(a) +
                             " expected " + std::to_string(b));
}
int main() {
  float *a, *b, *c, *g;
  int *id;
  half *ha, *hb;
  for (auto p : {&a, &b, &c, &g})
    CU(cudaMallocManaged(p, 256 * sizeof(float)));
  CU(cudaMallocManaged(&ha, 512));
  CU(cudaMallocManaged(&hb, 512));
  CU(cudaMallocManaged(&id, 256 * sizeof(int)));
  for (int i = 0; i < 256; i++) {
    a[i] = i % 7 - 3;
    b[i] = i % 5 - 2;
  }
  fp16_cast<<<1, 256>>>(a, ha, 256);
  fp16_cast<<<1, 256>>>(b, hb, 256);
  mma_tile<<<1, 32>>>(ha, hb, c);
  CU(cudaDeviceSynchronize());
  for (int i = 0; i < 128; i++) {
    float z = 0;
    for (int j = 0; j < 16; j++)
      z += a[i / 8 * 16 + j] * b[i % 8 * 16 + j];
    near(c[i], z);
  }
  transpose<<<1, dim3(16, 16)>>>(a, c, 13, 15);
  CU(cudaDeviceSynchronize());
  for (int i = 0; i < 195; i++)
    near(c[i % 15 * 13 + i / 15], a[i]);
  batched_gemm<<<dim3(1, 2), 64>>>(a, b, c, 8, 8, 8);
  CU(cudaDeviceSynchronize());
  for (int i = 0; i < 128; i++) {
    float z = 0;
    for (int j = 0; j < 8; j++)
      z += a[i / 8 * 8 + j] * b[i / 64 * 64 + j * 8 + i % 8];
    near(c[i], z);
  }
  softmax<<<4, 32>>>(a, c, 64);
  softmax_grad<<<4, 32>>>(c, b, g, 64);
  topk<<<4, 32>>>(a, id, 64, 3);
  CU(cudaDeviceSynchronize());
  for (int i = 0; i < 4; i++) {
    float z = 0, proj = 0;
    for (int j = 0; j < 64; j++) {
      int p = i * 64 + j;
      z += expf(a[p]);
      proj += c[p] * b[p];
    }
    for (int j = 0; j < 64; j++) {
      int p = i * 64 + j;
      near(c[p], expf(a[p]) / z);
      near(g[p], c[p] * (b[p] - proj));
    }
    for (int j = 0; j < 3; j++)
      near(id[i * 3 + j], 6 - i + 7 * j);
  }
  layernorm<<<4, 32>>>(a, c, 64);
  CU(cudaDeviceSynchronize());
  for (int i = 0; i < 4; i++) {
    float sum = 0, sq = 0;
    for (int j = 0; j < 64; j++) {
      float v = c[64 * i + j];
      sum += v;
      sq += v * v;
    }
    near(sum / 64, 0);
    near(sq / 64, 1);
  }
  a[0] = INFINITY;
  *id = 0;
  unscale<<<1, 256>>>(a, id, .5f, 256);
  CU(cudaDeviceSynchronize());
  near(*id, 1);
  near(a[1], -1);
  for (auto p : {a, b, c, g})
    CU(cudaFree(p));
  CU(cudaFree(id));
  CU(cudaFree(ha));
  CU(cudaFree(hb));
  Pool pool(1);
  {
    auto x = pool.get(50000);
    auto y = pool.get(65536);
    auto view = x;
    x.reset();
    if (pool.used != 524288)
      return 1;
  }
  if (pool.used || pool.fragmentation())
    return 2;
  std::cout
      << "PTX MMA, primitives, reference lifetime and coalescing passed\n";
}
