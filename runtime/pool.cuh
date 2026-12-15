#pragma once
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace forge {
inline void checked(cudaError_t e, const char *expr) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(e));
}
#define CU(x) ::forge::checked((x), #x)
struct Pool {
  // One owner thread and one ordered CUDA stream. Recycle only on that stream.
  char *base = nullptr;
  int top;
  size_t used = 0, peak = 0, capacity, spilled = 0;
  std::vector<std::set<size_t>> bins;
  explicit Pool(int mb) {
    if (mb < 1 || mb > 8192 || (mb & (mb - 1)))
      throw std::invalid_argument("pool MiB must be a power of two in 1..8192");
    capacity = size_t(mb) << 20;
    top = std::log2(capacity);
    bins.resize(top + 1);
    CU(cudaMalloc(&base, capacity));
    bins[top].insert(0);
  }
  Pool(const Pool &) = delete;
  ~Pool() { cudaFree(base); }
  double fragmentation() const {
    for (int k = top; k >= 0; k--)
      if (!bins[k].empty())
        return 1. - double(size_t(1) << k) / (capacity - used);
    return 0;
  }
  std::shared_ptr<float> get(size_t elements) {
    if (!elements || elements > size_t(1) << 30)
      throw std::length_error("invalid buffer size");
    int order = std::max(8, int(ceil(log2(elements * sizeof(float))))),
        k = order;
    while (k <= top && bins[k].empty())
      k++;
    if (k > top) {
      size_t bytes = elements * sizeof(float);
      if (!getenv("FORGE_SPILL") || bytes + spilled > capacity)
        throw std::runtime_error(
            "Forge pool OOM: reduce context or increase FORGE_MB");
      float *p;
      CU(cudaMallocManaged(&p, bytes));
      spilled += bytes;
      return {p, [this, bytes](float *p) {
                cudaFree(p);
                spilled -= bytes;
              }};
    }
    size_t offset = *bins[k].begin();
    bins[k].erase(offset);
    while (k > order) {
      --k;
      bins[k].insert(offset + (size_t(1) << k));
    }
    used += size_t(1) << order;
    peak = std::max(used, peak);
    return {reinterpret_cast<float *>(base + offset),
            [this, order, offset](float *) mutable {
              used -= size_t(1) << order;
              while (order < top) {
                auto buddy = offset ^ (size_t(1) << order);
                if (!bins[order].erase(buddy))
                  break;
                offset = std::min(offset, buddy);
                ++order;
              }
              bins[order].insert(offset);
            }};
  }
};
struct Pinned {
  int *data = nullptr;
  explicit Pinned(int n) { CU(cudaMallocHost(&data, n * sizeof(int))); }
  Pinned(const Pinned &) = delete;
  ~Pinned() { cudaFreeHost(data); }
};
} // namespace forge
