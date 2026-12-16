#pragma once
#include "../cuda/mixed.cuh"
#include "../cuda/precision.cuh"
#include "../cuda/register.cuh"
#include "pool.cuh"
#include <functional>
namespace forge {
struct Tensor {
  int rows, cols;
  std::shared_ptr<float> data, grad, scales;
  int bits = 32;
  float *x() const { return data.get(); }
  float *g() const { return grad.get(); }
  int n() const { return rows * cols; }
  void zero() const { CU(cudaMemsetAsync(g(), 0, n() * 4)); }
};
inline int blocks(int n) { return (n + 255) / 256; }
struct Tape {
  Pool &pool;
  bool training;
  Precision precision = Precision::FP32;
  float loss_scale = 1;
  Layout layout;
  std::vector<std::function<void()>> nodes;
  Tape(Pool &p, bool train) : pool(p), training(train) {}
  Tensor make(int m, int n) {
    if (m <= 0 || n <= 0 || int64_t(m) * n > 1073741824)
      throw std::invalid_argument("shape");
    Tensor a{m, n, pool.get(m * n), {}};
    if (training) {
      a.grad = pool.get(a.n());
      a.zero();
    }
    return a;
  }
  void backward() {
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it)
      (*it)();
    CU(cudaGetLastError());
    nodes.clear();
  }
  Tensor embed(Tensor w, int *ids, int t) {
    auto a = make(t, w.cols);
    lookup<<<blocks(a.n()), 256>>>(a.x(), w.x(), ids, a.n(), a.cols);
    if (training && w.g())
      nodes.emplace_back([=] {
        lookup_back<<<blocks(a.n()), 256>>>(w.g(), a.g(), ids, a.n(), a.cols);
      });
    return a;
  }
  Tensor linear(Tensor a, Tensor w) {
    if (a.cols != w.rows)
      throw std::invalid_argument("gemm shape");
    int m = a.rows, k = a.cols, n = w.cols;
    auto y = make(m, n);
    if (w.bits != 32) {
      if (training)
        throw std::logic_error("quantized tensors require inference mode");
      if (w.bits == 8)
        w8_gemm<<<blocks(m * n), 256>>>(a.x(), (signed char *)w.x(),
                                        w.scales.get(), y.x(), m, k, n);
      else
        w4_gemm<<<blocks(m * n), 256>>>(a.x(), (unsigned char *)w.x(),
                                        w.scales.get(), y.x(), m, k, n);
      return y;
    }
    auto fmt = precision;
    if (fmt != Precision::FP32 && !(m % 16 || n % 16 || k % 16)) {
      mixed_project<false, false>(fmt, a.x(), w.x(), y.x(), m, k, n);
      if (training)
        nodes.emplace_back([=] {
          mixed_project<false, true>(fmt, y.g(), w.x(), a.g(), m, n, k);
          if (w.g())
            mixed_project<true, false>(fmt, a.x(), y.g(), w.g(), k, m, n);
        });
      return y;
    }
    dim3 b(16, 16);
    project(a.x(), w.x(), y.x(), m, k, n);
    if (training)
      nodes.emplace_back([=] {
        gemm<false, true, true><<<dim3((k + 15) / 16, (m + 15) / 16), b>>>(
            y.g(), w.x(), a.g(), m, n, k);
        if (w.g())
          gemm<true, false, true><<<dim3((n + 15) / 16, (k + 15) / 16), b>>>(
              a.x(), y.g(), w.g(), k, m, n);
      });
    return y;
  }
  Tensor norm(Tensor a, Tensor w) {
    if (w.n() != a.cols)
      throw std::invalid_argument("norm shape");
    auto y = make(a.rows, a.cols);
    rms<<<a.rows, 32>>>(y.x(), a.x(), w.x(), a.cols);
    if (training)
      nodes.emplace_back([=] {
        rms_back<<<a.rows, 32>>>(a.g(), w.g(), a.x(), w.x(), y.g(), a.cols);
      });
    return y;
  }
  Tensor binary(Tensor a, Tensor b, bool gate = false) {
    if (a.rows != b.rows || a.cols != b.cols)
      throw std::invalid_argument("elementwise shape");
    auto y = make(a.rows, a.cols);
    int n = a.n();
    if (gate)
      swiglu<<<blocks(n), 256>>>(y.x(), a.x(), b.x(), n);
    else
      residual<<<blocks(n), 256>>>(y.x(), a.x(), b.x(), n);
    if (training)
      nodes.emplace_back([=] {
        if (gate)
          swiglu_back<<<blocks(n), 256>>>(a.g(), b.g(), a.x(), b.x(), y.g(), n);
        else {
          accumulate<<<blocks(n), 256>>>(a.g(), y.g(), n);
          accumulate<<<blocks(n), 256>>>(b.g(), y.g(), n);
        }
      });
    return y;
  }
  Tensor rope(Tensor a, int d, int offset) {
    auto y = make(a.rows, a.cols);
    rotate<false><<<blocks(a.n() / 2), 256>>>(y.x(), a.x(), a.n(), a.cols, d,
                                              offset, layout.positions);
    if (training)
      nodes.emplace_back([=] {
        rotate<true>
            <<<blocks(a.n() / 2), 256>>>(a.g(), y.g(), a.n(), a.cols, d, 0);
      });
    return y;
  }
  Tensor attention(Tensor q, Tensor k, Tensor v, int H, int G, int start,
                   float *keys, float *values) {
    int d = q.cols / H, heads = q.rows * H;
    auto y = make(q.rows, q.cols);
    auto stats = pool.get(heads);
    if (layout.positions) {
      cache_write<<<blocks(k.n()), 256>>>(layout, k.x(), v.x(), keys, values,
                                          k.n(), k.cols);
    } else if (keys) {
      CU(cudaMemcpyAsync(keys + start * k.cols, k.x(), k.n() * 4,
                         cudaMemcpyDeviceToDevice));
      CU(cudaMemcpyAsync(values + start * v.cols, v.x(), v.n() * 4,
                         cudaMemcpyDeviceToDevice));
    }
    attend<<<heads, 32>>>(y.x(), stats.get(), q.x(), keys ? keys : k.x(),
                          values ? values : v.x(), H, G, d, start, layout);
    if (training)
      nodes.emplace_back([=] {
        attend_back<<<heads, 32>>>(q.g(), k.g(), v.g(), q.x(), k.x(), v.x(),
                                   y.x(), y.g(), stats.get(), H, G, d);
      });
    return y;
  }
  float loss(Tensor a, int *ids, int accum, const float *teacher = nullptr) {
    int t = a.rows;
    auto losses = pool.get(t), logz = pool.get(t);
    nll<<<t, 32>>>(losses.get(), logz.get(), a.x(), ids, a.cols);
    if (teacher) {
      if (!training)
        throw std::logic_error("teacher on evaluation");
      distill_loss<<<t, 32>>>(losses.get(), a.g(), a.x(), teacher, ids,
                              logz.get(), a.cols, loss_scale / (t * accum));
    } else if (training)
      nodes.emplace_back([=] {
        nll_back<<<blocks(a.n()), 256>>>(a.g(), a.x(), logz.get(), ids, a.n(),
                                         a.cols, loss_scale / (t * accum));
      });
    std::vector<float> cpu(t);
    CU(cudaMemcpy(cpu.data(), losses.get(), 4 * t, cudaMemcpyDeviceToHost));
    double sum = 0;
    for (float v : cpu)
      sum += v;
    if (!std::isfinite(sum))
      throw std::runtime_error("nonfinite loss");
    return sum / t;
  }
};
} // namespace forge
