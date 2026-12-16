#pragma once
#include "../runtime/tensor.cuh"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace forge {
// One same-host shared mapping per launch attempt. Only the supervisor owns
// the file name. Each rank writes its own slice and reads its predecessor.
class Ring {
  int *header = nullptr;
  float *local = nullptr, *previous = nullptr;
  size_t bytes = 0, count = 0;
  void wait() {
    auto round = __atomic_load_n(header, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(header + 1, 1, __ATOMIC_ACQ_REL) == world) {
      __atomic_store_n(header + 1, 0, __ATOMIC_RELAXED);
      __atomic_add_fetch(header, 1, __ATOMIC_RELEASE);
      syscall(SYS_futex, header, FUTEX_WAKE, world, nullptr, nullptr, 0);
    } else {
      while (__atomic_load_n(header, __ATOMIC_ACQUIRE) == round) {
        timespec limit{120, 0};
        long rc =
            syscall(SYS_futex, header, FUTEX_WAIT, round, &limit, nullptr, 0);
        if (rc < 0 && errno != EAGAIN && errno != EINTR)
          throw std::runtime_error("ring barrier failed");
      }
    }
  }
  void exchange(int shard, bool sum) {
    size_t start = count * shard / world, end = count * (shard + 1) / world;
    if (sum) {
      for (size_t i = start; i < end; i++)
        local[i] += previous[i];
    } else
      std::copy(previous + start, previous + end, local + start);
    wait();
  }

public:
  int world = 1, rank = 0;
  Ring(int weights, int accum) {
    auto name = getenv("FORGE_RING");
    if (!name)
      return;
    if (!getenv("FORGE_WORLD") || !getenv("FORGE_RANK"))
      throw std::runtime_error("missing rank");
    world = std::stoi(getenv("FORGE_WORLD"));
    rank = std::stoi(getenv("FORGE_RANK"));
    if (world < 2 || world > 8 || rank < 0 || rank >= world || accum < world)
      throw std::invalid_argument("rank or batch size");
    count = size_t(weights) + 1;
    bytes = 4096 + count * world * sizeof(float);
    int fd = open(name, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    struct stat st {};
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) ||
        st.st_uid != getuid() || size_t(st.st_size) != bytes)
      throw std::runtime_error("invalid collective mapping");
    auto ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED)
      throw std::runtime_error("collective mmap");
    header = (int *)ptr;
    auto base = (float *)((char *)ptr + 4096);
    local = base + count * rank;
    previous = base + count * ((rank + world - 1) % world);
    wait();
  }
  Ring(const Ring &) = delete;
  ~Ring() {
    if (header)
      munmap(header, bytes);
  }
  void sync() {
    if (header)
      wait();
  }
  void broadcast(float &value) {
    if (!header)
      return;
    if (rank == 0)
      std::memcpy(header + 16, &value, 4);
    wait();
    std::memcpy(&value, header + 16, 4);
    wait();
  }
  void reduce(const std::vector<Tensor> &weights, float &loss) {
    if (!header)
      return;
    size_t i = 0;
    for (const auto &a : weights) {
      CU(cudaMemcpy(local + i, a.g(), 4 * a.n(), cudaMemcpyDeviceToHost));
      i += a.n();
    }
    local[i] = loss;
    wait();
    for (int step = 1; step < world; step++)
      exchange((rank + world - step) % world, true);
    for (int step = 0; step < world - 1; step++)
      exchange((rank + world - step) % world, false);
    i = 0;
    for (const auto &a : weights) {
      CU(cudaMemcpy(a.g(), local + i, 4 * a.n(), cudaMemcpyHostToDevice));
      i += a.n();
    }
    loss = local[i];
    wait();
  }
};
} // namespace forge
