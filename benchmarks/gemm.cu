#include "../cuda/ops.cuh"
#include "../runtime/pool.cuh"
#include <cublas_v2.h>
#include <random>
using namespace forge;
void blas(cublasStatus_t x) {
  if (x != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS failed");
}
int main() {
  Pool p(64);
  cublasHandle_t h;
  blas(cublasCreate(&h));
  blas(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
  cudaEvent_t a, b;
  CU(cudaEventCreate(&a));
  CU(cudaEventCreate(&b));
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> u(-.5f, .5f);
  std::cout << "n,rep,forge_ms,cublas_ms,max_abs\n";
  for (int n : {128, 384, 1024}) {
    auto x = p.get(n * n), y = p.get(n * n), z = p.get(n * n),
         ref = p.get(n * n);
    std::vector<float> f(n * n), r(n * n);
    for (auto &i : f)
      i = u(gen);
    for (auto &i : r)
      i = u(gen);
    CU(cudaMemcpy(x.get(), f.data(), n * n * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(y.get(), r.data(), n * n * 4, cudaMemcpyHostToDevice));
    float one = 1, zero = 0;
    auto run = [&](bool custom) {
      CU(cudaEventRecord(a));
      for (int i = 0; i < 20; i++) {
        if (custom)
          gemm<false, false, false><<<dim3(n / 16, n / 16), dim3(16, 16)>>>(
              x.get(), y.get(), z.get(), n, n, n);
        else
          blas(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, y.get(),
                           n, x.get(), n, &zero, ref.get(), n));
      }
      CU(cudaEventRecord(b));
      CU(cudaEventSynchronize(b));
      float ms;
      CU(cudaEventElapsedTime(&ms, a, b));
      return ms / 20;
    };
    run(true);
    run(false);
    CU(cudaMemcpy(f.data(), z.get(), n * n * 4, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(r.data(), ref.get(), n * n * 4, cudaMemcpyDeviceToHost));
    float err = 0;
    for (size_t j = 0; j < f.size(); j++) {
      if (!std::isfinite(f[j] - r[j]))
        return 1;
      err = std::max(err, fabsf(f[j] - r[j]));
    }
    if (err > 1e-4)
      return 2;
    for (int i = 0; i < 11; i++) {
      float t = run(i % 2), v = run(!(i % 2));
      std::cout << n << "," << i << "," << (i % 2 ? t : v) << ","
                << (i % 2 ? v : t) << "," << err << std::endl;
    }
  }
  CU(cudaEventDestroy(a));
  CU(cudaEventDestroy(b));
  blas(cublasDestroy(h));
}
