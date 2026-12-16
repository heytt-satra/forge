#pragma once
#include "../training/state.cuh"
#include "graphs.cuh"
#include <map>
#include <numeric>

namespace forge {
// A refcounted physical page spans all layers. Full prompt pages may be
// shared, mutable tail pages are owned by a single sequence.
struct PagePool {
  using Page = shared_ptr<int>;
  struct Entry {
    Page page;
    uint64_t time;
  };
  vector<int> free;
  map<vector<int>, Entry> prefixes;
  uint64_t clock = 0, hits = 0;
  const int capacity;
  explicit PagePool(int n) : capacity(n) {
    for (int i = 0; i < n; i++)
      free.push_back(i);
  }
  Page acquire() {
    while (free.empty()) {
      auto victim = prefixes.end();
      for (auto i = prefixes.begin(); i != prefixes.end(); ++i)
        if (i->second.page.use_count() == 1 &&
            (victim == prefixes.end() || i->second.time < victim->second.time))
          victim = i;
      if (victim == prefixes.end())
        throw runtime_error("KV budget exhausted");
      prefixes.erase(victim);
    }
    int index = free.back();
    free.pop_back();
    return Page(new int(index), [this](int *i) {
      free.push_back(*i);
      delete i;
    });
  }
};
struct Sequence {
  vector<PagePool::Page> pages;
  int pos = 0, token = -1, k = 1, used = 0;
  mt19937 rng;
};
inline int paged(Decoder &model) {
  const Config c = model.c;
  constexpr int slots = 8;
  int per = (c.context + PAGE - 1) / PAGE, capacity = per * slots;
  if (c.context > 4096)
    throw runtime_error("unsupported context");
  Cache cache(model.pool, c, capacity * PAGE);
  PagePool pool(capacity);
  Sequence seq[slots];
  const int maxRows = c.context * slots;
  auto metadata = model.pool.get(3 * maxRows + slots * per);
  auto device = (int *)metadata.get();
  vector<int> host(3 * maxRows + slots * per);
  int *positions = host.data() + maxRows, *owners = positions + maxRows,
      *tables = owners + maxRows;
  DecodeGraphs graphs;
  Tape tape(model.pool, false);
  tape.layout = {device + maxRows, device + 2 * maxRows, device + 3 * maxRows,
                 per};
  cout << "ready" << endl;
  int batch;
  while (cin >> batch) {
    if (batch < 0 || batch > slots)
      throw runtime_error("batch bounds");
    vector<int> order(batch), last(batch);
    vector<vector<int>> prompt(batch);
    bool seen[slots] = {};
    for (int i = 0; i < batch; i++) {
      int s, n;
      if (!(cin >> s >> n) || s < 0 || s >= slots || seen[s] || n < 0 ||
          n > c.context)
        throw runtime_error("invalid slot");
      seen[s] = true;
      order[i] = s;
      auto &q = seq[s];
      if (n) {
        q = Sequence{};
        int seed;
        if (!(cin >> q.k >> seed >> q.used) || q.k < 1 || q.k > 64 ||
            q.used < 256 || q.used > c.vocab)
          throw runtime_error("sampling bounds");
        q.rng.seed(seed);
        prompt[i].resize(n);
        for (int &id : prompt[i])
          if (!(cin >> id) || id < 0 || id >= q.used)
            throw runtime_error("invalid prompt");
      } else if (q.token < 0 || q.pos >= c.context)
        throw runtime_error("invalid continuation");
    }
    for (int s = 0; s < slots; s++)
      if (!seen[s])
        seq[s] = Sequence{};
    int rows = 0;
    for (int i = 0; i < batch; i++) {
      int s = order[i];
      auto &q = seq[s];
      auto &input = prompt[i];
      if (!input.empty()) {
        // Leave the last token uncached to obtain its current logits.
        for (int end = PAGE; end < (int)input.size(); end += PAGE) {
          vector<int> key(input.begin(), input.begin() + end);
          auto found = pool.prefixes.find(key);
          if (found == pool.prefixes.end())
            break;
          found->second.time = ++pool.clock;
          q.pages.push_back(found->second.page);
          q.pos += PAGE;
          pool.hits++;
        }
      }
      int end = input.empty() ? q.pos + 1 : int(input.size());
      for (; q.pos < end; q.pos++) {
        if (q.pos % PAGE == 0)
          q.pages.push_back(pool.acquire());
        host[rows] = input.empty() ? q.token : input[q.pos];
        positions[rows] = q.pos;
        owners[rows++] = s;
      }
      for (size_t j = 0; j < q.pages.size(); j++)
        tables[s * per + j] = *q.pages[j];
      last[i] = rows - 1;
    }
    if (batch) {
      CU(cudaMemcpy(device, host.data(), host.size() * sizeof(int),
                    cudaMemcpyHostToDevice));
      Tensor eager{};
      float *logits;
      if (graphs.accepts(rows)) {
        logits = graphs.launch(model, tape.layout, device, rows, cache);
      } else {
        eager = model.forward(tape, device, rows, 0, &cache);
        logits = eager.x();
      }
      vector<float> cpu(c.vocab);
      for (int i = 0; i < batch; i++) {
        auto &q = seq[order[i]];
        CU(cudaMemcpy(cpu.data(), logits + last[i] * c.vocab, c.vocab * 4,
                      cudaMemcpyDeviceToHost));
        vector<int> rank(q.used);
        iota(rank.begin(), rank.end(), 0);
        for (int j = 0; j < q.used; j++)
          if (!isfinite(cpu[j]))
            throw runtime_error("nonfinite logits");
        partial_sort(rank.begin(), rank.begin() + q.k, rank.end(),
                     [&](int a, int b) {
                       return cpu[a] == cpu[b] ? a < b : cpu[a] > cpu[b];
                     });
        vector<double> probs(q.k);
        for (int j = 0; j < q.k; j++)
          probs[j] = exp(double(cpu[rank[j]] - cpu[rank[0]]));
        q.token =
            rank[discrete_distribution<int>(probs.begin(), probs.end())(q.rng)];
        auto &input = prompt[i];
        for (int end = PAGE; end <= (int)input.size(); end += PAGE) {
          vector<int> key(input.begin(), input.begin() + end);
          pool.prefixes[key] = {q.pages[end / PAGE - 1], ++pool.clock};
        }
      }
    }
    cout << pool.hits << " " << capacity - pool.free.size() << " " << capacity;
    for (auto s : order)
      cout << " " << seq[s].token;
    cout << endl;
  }
  return 0;
}
} // namespace forge
