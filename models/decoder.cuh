#pragma once
#include "../distributed/ring.cuh"
#include "../runtime/tensor.cuh"
#include <filesystem>
#include <fstream>
#include <random>
namespace forge {
struct Config {
  int width = 32, heads = 2, groups = 1, hidden = 80, layers = 1, vocab = 320,
      context = 32;
  void validate() const {
    if (width < 2 || width > 1024 || heads < 1 || groups < 1 || width % heads ||
        heads % groups || width / heads > 32 || (width / heads) % 2 ||
        hidden < 1 || hidden > 4096 || layers < 1 || layers > 32 ||
        vocab < 256 || vocab > 32768 || context < 2 || context > 4096)
      throw std::invalid_argument("invalid config");
  }
};
struct Cache {
  std::vector<std::shared_ptr<float>> k, v;
  Cache(Pool &p, Config c, int tokens = 0) {
    for (int i = 0; i < c.layers; i++) {
      int n = (tokens ? tokens : c.context) * c.groups * (c.width / c.heads);
      k.push_back(p.get(n));
      v.push_back(p.get(n));
    }
  }
};
struct Decoder {
  Pool &pool;
  Config c;
  std::vector<Tensor> w, m, v;
  int count = 0;
  Decoder(Pool &pool, Config c, bool training, int seed) : pool(pool), c(c) {
    c.validate();
    Tape init(pool, training), aux(pool, false);
    std::mt19937 rng(seed);
    auto param = [&](int r, int n, bool gain = false) {
      auto a = init.make(r, n);
      std::vector<float> x(a.n(), 1);
      if (!gain) {
        std::normal_distribution<float> dist(0, r == c.vocab ? .07f
                                                             : .6f / sqrtf(r));
        for (auto &z : x)
          z = dist(rng);
      }
      CU(cudaMemcpy(a.x(), x.data(), 4 * a.n(), cudaMemcpyHostToDevice));
      w.push_back(a);
      count += a.n();
      if (training) {
        m.push_back(aux.make(r, n));
        v.push_back(aux.make(r, n));
        CU(cudaMemset(m.back().x(), 0, 4 * a.n()));
        CU(cudaMemset(v.back().x(), 0, 4 * a.n()));
      }
    };
    int d = c.width, g = c.groups * (d / c.heads), f = c.hidden;
    param(c.vocab, d);
    for (int i = 0; i < c.layers; i++) {
      param(1, d, true);
      param(d, d);
      param(d, g);
      param(d, g);
      param(d, d);
      param(1, d, true);
      param(d, f);
      param(d, f);
      param(f, d);
    }
    param(1, d, true);
    param(d, c.vocab);
  }
  void quantize(int bits) {
    if (bits == 32)
      return;
    if (bits != 4 && bits != 8)
      throw std::invalid_argument("bits");
    for (size_t i = 1; i < w.size(); i++) {
      auto &a = w[i];
      if (a.rows == 1)
        continue;
      auto packed = pool.get((a.n() * bits + 31) / 32);
      a.scales = pool.get(a.cols);
      channel_scale<<<a.cols, 32>>>(a.x(), a.scales.get(), a.rows, a.cols,
                                    bits == 8 ? 127 : 7);
      if (bits == 8)
        pack8<<<blocks(a.n()), 256>>>(a.x(), (signed char *)packed.get(),
                                      a.scales.get(), a.n(), a.cols);
      else
        pack4<<<blocks((a.n() + 1) / 2), 256>>>(a.x(),
                                                (unsigned char *)packed.get(),
                                                a.scales.get(), a.n(), a.cols);
      a.data = packed;
      a.bits = bits;
    }
  }
  std::function<Tensor(Tape &, Tensor, int)> adapter;
  bool checkpoint = false;
  Tensor layer(Tape &t, Tensor x, int b, int start, Cache *cache) {
    int i = b * 9 + 1, d = c.width / c.heads;
    auto a = t.norm(x, w[i++]);
    auto q = t.rope(adapter ? adapter(t, a, i) : t.linear(a, w[i]), d, start);
    i++;
    auto k = t.rope(t.linear(a, w[i++]), d, start);
    auto val = adapter ? adapter(t, a, i) : t.linear(a, w[i]);
    i++;
    auto o = t.attention(q, k, val, c.heads, c.groups, start,
                         cache ? cache->k[b].get() : nullptr,
                         cache ? cache->v[b].get() : nullptr);
    x = t.binary(x, t.linear(o, w[i++]));
    a = t.norm(x, w[i++]);
    auto gate = t.linear(a, w[i++]);
    auto up = t.linear(a, w[i++]);
    x = t.binary(x, t.linear(t.binary(gate, up, true), w[i++]));
    return x;
  }
  Tensor forward(Tape &t, int *ids, int len, int start = 0,
                 Cache *cache = nullptr) {
    if (start < 0 || len < 1 ||
        len > (t.layout.positions ? 8 : 1) * c.context - start ||
        (start && !cache) || (t.training && cache))
      throw std::invalid_argument("context");
    auto x = t.embed(w[0], ids, len);
    int i = 1 + 9 * c.layers;
    for (int b = 0; b < c.layers; b++) {
      if (!checkpoint || !t.training) {
        x = layer(t, x, b, start, cache);
        continue;
      }
      // Retain only boundary tensors. The inner tape rebuilds each layer once
      // in reverse order and accumulates into the original input gradient.
      Tape light(pool, false);
      light.precision = t.precision;
      auto y = layer(light, x, b, 0, nullptr);
      y.grad = pool.get(y.n());
      y.zero();
      auto fmt = t.precision;
      t.nodes.emplace_back([this, x, y, b, fmt] {
        Tape replay(pool, true);
        replay.precision = fmt;
        auto out = layer(replay, x, b, 0, nullptr);
        CU(cudaMemcpyAsync(out.g(), y.g(), y.n() * 4,
                           cudaMemcpyDeviceToDevice));
        replay.backward();
      });
      x = y;
    }
    return t.linear(t.norm(x, w[i]), w[i + 1]);
  }
  bool finite_gradients(float scale) {
    auto flag = pool.get(1);
    CU(cudaMemsetAsync(flag.get(), 0, 4));
    for (auto &a : w)
      unscale<<<blocks(a.n()), 256>>>(a.g(), (int *)flag.get(), 1.f / scale,
                                      a.n());
    int overflow = 0;
    CU(cudaMemcpy(&overflow, flag.get(), 4, cudaMemcpyDeviceToHost));
    if (overflow)
      for (auto &a : w)
        a.zero();
    return !overflow;
  }
  static float update(Pool &pool, std::vector<Tensor> &w,
                      std::vector<Tensor> &m, std::vector<Tensor> &v, int step,
                      float lr, Ring *ring = nullptr) {
    auto s = pool.get(1);
    CU(cudaMemsetAsync(s.get(), 0, 4));
    for (auto &a : w)
      sum_squares<<<blocks(a.n()), 256>>>(s.get(), a.g(), a.n());
    float norm;
    CU(cudaMemcpy(&norm, s.get(), 4, cudaMemcpyDeviceToHost));
    if (ring)
      ring->broadcast(norm);
    norm = sqrtf(norm);
    if (!std::isfinite(norm))
      throw std::runtime_error("nonfinite gradient");
    for (size_t i = 0; i < w.size(); i++) {
      auto a = w[i];
      adamw<<<blocks(a.n()), 256>>>(a.x(), m[i].x(), v[i].x(), a.g(), a.n(), lr,
                                    1.f / std::max(1.f, norm),
                                    1 - powf(.9f, step), 1 - powf(.999f, step),
                                    a.rows == 1 ? 0 : .01f);
      a.zero();
    }
    return norm;
  }
};
} // namespace forge
