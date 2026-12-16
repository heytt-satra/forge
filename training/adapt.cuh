#pragma once
#include "state.cuh"
namespace forge {
// Only accept a trusted local Forge checkpoint. Validate before using shapes.
inline Header checkpoint_header(const string &dir) {
  Header h{};
  ifstream f(dir + "/state.bin", ios::binary);
  if (!f.read(reinterpret_cast<char *>(&h), sizeof h) || h.step < 1 ||
      h.step > h.total)
    throw runtime_error("invalid source checkpoint");
  h.c.validate();
  return h;
}
struct Adapter {
  Decoder &base;
  vector<Tensor> weights, m, v;
  vector<int> targets;
  int parameters = 0;
  Adapter(Decoder &model, int rank) : base(model) {
    if (rank < 1 || rank > model.c.width / model.c.heads * model.c.groups)
      throw invalid_argument("invalid adapter rank");
    Tape train(base.pool, true), plain(base.pool, false);
    mt19937 rng(1234);
    for (int layer = 0; layer < base.c.layers; layer++) {
      for (int offset : {2, 4}) {
        int id = 1 + 9 * layer + offset - 1;
        targets.push_back(id);
        auto &w = base.w[id];
        auto left = train.make(w.rows, rank), right = train.make(rank, w.cols);
        normal_distribution<float> init(0, .1f / sqrtf(rank));
        vector<float> values(left.n());
        for (auto &x : values)
          x = init(rng);
        CU(cudaMemcpy(left.x(), values.data(), values.size() * 4,
                      cudaMemcpyHostToDevice));
        CU(cudaMemset(right.x(), 0, right.n() * 4));
        for (auto matrix : {left, right}) {
          weights.push_back(matrix);
          parameters += matrix.n();
          m.push_back(plain.make(matrix.rows, matrix.cols));
          v.push_back(plain.make(matrix.rows, matrix.cols));
          CU(cudaMemset(m.back().x(), 0, matrix.n() * 4));
          CU(cudaMemset(v.back().x(), 0, matrix.n() * 4));
        }
      }
    }
    base.adapter = [this](Tape &t, Tensor x, int id) {
      auto found = find(targets.begin(), targets.end(), id);
      if (found == targets.end())
        throw logic_error("adapter layout mismatch");
      int i = 2 * (found - targets.begin());
      auto delta = t.linear(t.linear(x, weights[i]), weights[i + 1]);
      return t.binary(t.linear(x, base.w[id]), delta);
    };
  }
  void merge(const string &path) {
    // Persist compact factors in Q, V order per layer. The merged checkpoint
    // remains readable by the regular inference process without adapter code.
    ofstream f;
    f.exceptions(ios::badbit | ios::failbit);
    f.open(path + ".tmp", ios::binary);
    for (auto &a : weights) {
      vector<float> cpu(a.n());
      CU(cudaMemcpy(cpu.data(), a.x(), a.n() * 4, cudaMemcpyDeviceToHost));
      f.write((char *)cpu.data(), cpu.size() * 4);
    }
    f.close();
    filesystem::rename(path + ".tmp", path);
    for (size_t i = 0; i < targets.size(); i++) {
      auto &w = base.w[targets[i]];
      auto &a = weights[2 * i];
      gemm<false, false, true>
          <<<dim3((w.cols + 15) / 16, (w.rows + 15) / 16), dim3(16, 16)>>>(
              a.x(), weights[2 * i + 1].x(), w.x(), w.rows, a.cols, w.cols);
    }
    base.adapter = {};
    CU(cudaDeviceSynchronize());
  }
};
} // namespace forge
