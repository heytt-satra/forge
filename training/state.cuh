#pragma once
#include "../models/decoder.cuh"
#include <cstring>
namespace forge {
using namespace std;
struct Header {
  int magic = 0x464f5232;
  Config c;
  int step = 0, seed = 42, total = 0, accum = 1;
  float rate = .003f;
  // Previously padding. Only v3 interprets this word.
  float scale = 0;
  uint64_t data = 0;
};
static_assert(sizeof(Header) == 64);
inline uint64_t digest(const void *p, size_t n,
                       uint64_t a = 14695981039346656037ULL) {
  auto bytes = static_cast<const unsigned char *>(p);
  while (n--)
    a = (a ^ *bytes++) * 1099511628211ULL;
  return a;
}
inline void transfer(const string &file, Header &h, Decoder &model, bool save,
                     bool gradients = false) {
  string path = save ? file + ".tmp" : file;
  fstream f;
  f.exceptions(ios::badbit | ios::failbit);
  f.open(path, ios::binary | (save ? ios::out | ios::trunc : ios::in));
  uint64_t hash = 14695981039346656037ULL;
  auto io = [&](void *p, size_t n) {
    if (save)
      f.write((char *)p, n);
    else
      f.read((char *)p, n);
    hash = digest(p, n, hash);
  };
  Header hh = h;
  io(&hh, sizeof(hh));
  if (hh.magic == 0x464f5232 || hh.magic == 0x464f5234)
    hh.scale = 0;
  else if (hh.magic != 0x464f5233 || !isfinite(hh.scale) ||
           (hh.scale != -1 && (hh.scale < 1 || hh.scale > 16777216)))
    throw runtime_error("invalid precision state");
  if (memcmp(&hh.c, &h.c, sizeof(Config)) || hh.data != h.data ||
      hh.total != h.total || hh.rate != h.rate || hh.accum != h.accum ||
      hh.seed != h.seed || hh.step < 0 || hh.step > h.total)
    throw runtime_error("checkpoint/config mismatch");
  h = hh;
  for (auto group : {&model.w, &model.m, &model.v}) {
    if (gradients && group == &model.v)
      break;
    for (size_t i = 0; i < model.w.size(); ++i) {
      auto &a = model.w[i];
      int n = a.n();
      vector<float> cpu(n);
      float *dev = group->empty() ? nullptr : group->at(i).x();
      if (gradients && group == &model.m)
        dev = a.g();
      if (save && dev)
        CU(cudaMemcpy(cpu.data(), dev, n * 4, cudaMemcpyDeviceToHost));
      io(cpu.data(), n * 4);
      if (!save && dev)
        CU(cudaMemcpy(dev, cpu.data(), n * 4, cudaMemcpyHostToDevice));
    }
  }
  if (save) {
    f.write((char *)&hash, 8);
    f.flush();
    f.close();
    filesystem::rename(path, file);
  } else {
    uint64_t check;
    f.read((char *)&check, 8);
    if (hash != check || f.peek() != EOF)
      throw runtime_error("checkpoint checksum mismatch");
  }
}
inline vector<int> load(const string &path, int vocab, int t) {
  ifstream f(path, ios::binary | ios::ate);
  long n = f.tellg();
  if (n < 4 * (t + 1) || n % 4 || n > 64 * 1024 * 1024)
    throw runtime_error("invalid data file");
  f.seekg(0);
  vector<int> x(n / 4);
  if (!f.read((char *)x.data(), n))
    throw runtime_error("short data read");
  for (auto a : x)
    if (a < 0 || a >= vocab)
      throw runtime_error("bad token");
  return x;
}
} // namespace forge
