#pragma once
#include "../training/state.cuh"
#include "paged.cuh"
#include <numeric>
#include <sstream>
namespace forge {
inline int decode(Decoder &model, string op, const vector<int> &valid) {
  if (op == "paged")
    return paged(model);
  auto c = model.c;
  auto &p = model.pool;
  Cache cache(p, c);
  Tape t(p, false);
  auto buf = p.get(c.context);
  auto ids = (int *)buf.get();
  auto logits = [&](const int *data, int n, int offset, bool cached) {
    CU(cudaMemcpy(ids, data, n * 4, cudaMemcpyHostToDevice));
    auto a = model.forward(t, ids, n, offset, cached ? &cache : nullptr);
    vector<float> result(c.vocab);
    CU(cudaMemcpy(result.data(), a.x() + (n - 1) * c.vocab, c.vocab * 4,
                  cudaMemcpyDeviceToHost));
    for (float x : result)
      if (!isfinite(x))
        throw runtime_error("nonfinite logits");
    return result;
  };
  if (op == "check-cache") {
    float err = 0;
    for (int i = 0; i < min(c.context, 32); i++) {
      auto a = logits(valid.data(), i + 1, 0, false),
           b = logits(valid.data() + i, 1, i, true);
      for (int j = 0; j < c.vocab; j++)
        err = max(err, abs(a[j] - b[j]));
    }
    cout << "KV max_abs=" << err << endl;
    return err > 1e-4;
  }
  if (op != "serve")
    throw runtime_error("unknown operation");
  string line;
  cout << "ready" << endl;
  while (getline(cin, line)) {
    istringstream in(line);
    int limit, k, seed, used;
    if (!(in >> limit >> k >> seed >> used) || limit < 1 || k < 1 || k > 64 ||
        used < 256 || used > c.vocab)
      throw runtime_error("invalid sampling");
    int id;
    vector<int> prompt;
    while (in >> id) {
      if (id < 0 || id >= used)
        throw runtime_error("invalid token");
      prompt.push_back(id);
    }
    int pos = prompt.size();
    if (!pos || pos + limit - 1 > c.context)
      throw runtime_error("context overflow");
    mt19937 rng(seed);
    auto x = logits(prompt.data(), pos, 0, true);
    for (int j = 0; j < limit; j++) {
      vector<int> rank(used);
      iota(rank.begin(), rank.end(), 0);
      partial_sort(
          rank.begin(), rank.begin() + k, rank.end(),
          [&](int a, int b) { return x[a] == x[b] ? a < b : x[a] > x[b]; });
      vector<double> probs(k);
      for (int r = 0; r < k; r++)
        probs[r] = exp(double(x[rank[r]] - x[rank[0]]));
      int token =
          rank[discrete_distribution<int>(probs.begin(), probs.end())(rng)];
      cout << token << endl;
      if (j + 1 < limit)
        x = logits(&token, 1, pos++, true);
    }
  }
  return 0;
}
} // namespace forge
