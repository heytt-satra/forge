#include "../inference/decode.cuh"
#include "adapt.cuh"
#include "state.cuh"
#include <chrono>
#include <cstring>
#include <iomanip>
#include <sstream>
using namespace forge;
int main(int argc, char **argv) try {
  if (argc < 3)
    throw runtime_error("forge train|dump|serve|check-cache DIR");
  string op = argv[1], dir = string(argv[2]) + "/";
  Header h{};
  Config &c = h.c;
  ifstream config(dir + "config");
  if (!(config >> c.width >> c.heads >> c.groups >> c.hidden >> c.layers >>
        c.vocab >> c.context >> h.total >> h.accum >> h.rate >> h.seed) ||
      h.total < 1 || h.total > 1000000 || h.accum < 1 || h.accum > 256 ||
      !(h.rate > 0 && h.rate <= .1f))
    throw runtime_error("bad config");
  c.validate();
  auto train = load(dir + "train.bin", c.vocab, c.context),
       valid = load(dir + "valid.bin", c.vocab, c.context);
  h.data = digest(valid.data(), valid.size() * 4,
                  digest(train.data(), train.size() * 4));
  Pool pool(getenv("FORGE_MB") ? stoi(getenv("FORGE_MB")) : 256);
  bool adapt = op == "adapt", distill = op == "distill",
       tuning = adapt || distill;
  if (tuning && (argc != 5 || getenv("FORGE_RING") ||
                 filesystem::exists(dir + "state.bin")))
    throw runtime_error("tune requires a fresh run, a source and rank");
  bool training = op == "train" || op == "dump" || tuning;
  Decoder model(pool, c, training && !adapt, h.seed);
  unique_ptr<Adapter> adapter;
  unique_ptr<Decoder> teacher;
  if (tuning) {
    string base = argv[3];
    Header source = checkpoint_header(base);
    if (source.c.vocab != c.vocab || source.c.context < c.context)
      throw runtime_error("source shape");
    if (adapt) {
      if (memcmp(&source.c, &c, sizeof(c)))
        throw runtime_error("base model layout");
      transfer(base + "/state.bin", source, model, false);
      adapter = make_unique<Adapter>(model, stoi(argv[4]));
    } else {
      teacher = make_unique<Decoder>(pool, source.c, false, source.seed);
      transfer(base + "/state.bin", source, *teacher, false);
    }
  }
  string ck = dir + "state.bin";
  if (op != "dump" && filesystem::exists(ck))
    transfer(ck, h, model, false);
  string fmt = getenv("FORGE_PRECISION") ? getenv("FORGE_PRECISION") : "";
  if (training && h.magic == 0x464f5234)
    throw runtime_error("merged inference artifact cannot resume training");
  if (adapt && !fmt.empty() && fmt != "fp32")
    throw runtime_error("LoRA uses FP32");
  if (h.step && training) {
    string saved = h.scale < 0 ? "bf16" : h.scale > 0 ? "fp16" : "fp32";
    if (!fmt.empty() && fmt != saved)
      throw runtime_error("checkpoint precision mismatch");
    fmt = saved;
  } else if (training && !fmt.empty() && fmt != "fp32") {
    if (fmt != "fp16" && fmt != "bf16")
      throw runtime_error("unknown precision");
    h.magic = 0x464f5233;
    h.scale = fmt == "bf16" ? -1.f : 1024.f;
    if (fmt == "fp16" && getenv("FORGE_INITIAL_SCALE")) {
      h.scale = stof(getenv("FORGE_INITIAL_SCALE"));
      if (!(h.scale >= 1 && h.scale <= 16777216))
        throw runtime_error("invalid scale");
    }
  }
  model.checkpoint =
      getenv("FORGE_RECOMPUTE") && string(getenv("FORGE_RECOMPUTE")) == "1";
  if (!training) {
    if (!h.step)
      throw runtime_error("missing model");
    model.quantize(getenv("FORGE_BITS") ? stoi(getenv("FORGE_BITS")) : 32);
    if (op != "eval")
      return decode(model, op, valid);
  }
  int T = c.context;
  Pinned host(T + 1);
  auto buf = pool.get(T + 1);
  int *ids = (int *)buf.get();
  auto batch = [&](const vector<int> &data, size_t offset, bool back) {
    copy_n(data.data() + offset, T + 1, host.data);
    CU(cudaMemcpyAsync(ids, host.data, 4 * (T + 1), cudaMemcpyHostToDevice));
    Tape tape(pool, back);
    if (back) {
      tape.precision = h.scale < 0   ? Precision::BF16
                       : h.scale > 0 ? Precision::FP16
                                     : Precision::FP32;
      tape.loss_scale = max(1.f, h.scale);
    }
    auto logits = model.forward(tape, ids, T);
    Tape frozen(pool, false);
    Tensor target{};
    if (teacher && back)
      target = teacher->forward(frozen, ids, T);
    float loss = tape.loss(logits, ids + 1, back ? h.accum : 1, target.x());
    if (back)
      tape.backward();
    return loss;
  };
  cout << setprecision(9);
  if (op == "eval") {
    int samples = min(16, int((valid.size() - 1) / T));
    double loss = 0;
    for (int i = 0; i < samples; i++)
      loss += batch(valid, i * T, false) / samples;
    cout << loss << " " << pool.used << endl;
    return 0;
  }
  if (op == "dump") {
    float loss = batch(train, 0, true);
    if (!model.finite_gradients(max(1.f, h.scale)))
      throw runtime_error("overflow in probe");
    transfer(dir + "probe.bin", h, model, true, true);
    cout << loss << endl;
    return 0;
  }
  Ring ring(model.count, h.accum);
  int stop = !tuning && argc > 3 ? min(stoi(argv[3]), h.total) : h.total;
  int interval = !tuning && argc > 4 ? max(1, stoi(argv[4])) : 25;
  auto start = chrono::steady_clock::now();
  int first = h.step, retries = 0;
  for (int step = h.step + 1; step <= stop; step++) {
    float loss = 0;
    for (int j = ring.rank; j < h.accum; j += ring.world) {
      mt19937 rng(h.seed + uint32_t(step - 1) * h.accum + j);
      size_t offset = rng() % (train.size() - T);
      loss += batch(train, offset, true) / h.accum;
    }
    ring.reduce(model.w, loss);
    if (h.scale != 0 && !model.finite_gradients(max(1.f, h.scale))) {
      if (h.scale <= 1)
        throw runtime_error("nonfinite gradient at minimum scale");
      h.scale = max(1.f, h.scale * .5f);
      retries++;
      step--;
      continue;
    }
    if (h.scale > 0 && step % 64 == 0)
      h.scale = min(65536.f, h.scale * 2);
    float lr =
        h.rate * (.55f + .45f * cosf(3.14159265f * (step - 1) / h.total));
    float norm = adapter ? Decoder::update(pool, adapter->weights, adapter->m,
                                           adapter->v, step, lr)
                         : Decoder::update(pool, model.w, model.m, model.v,
                                           step, lr, &ring);
    h.step = step;
    if (ring.rank == 0 && (step == 1 || step % interval == 0 || step == stop)) {
      double val = 0;
      int samples = min(16, int((valid.size() - 1) / T));
      for (int j = 0; j < samples; j++)
        val += batch(valid, j * T, false) / samples;
      if (val > 80)
        throw runtime_error("diverged");
      if (!tuning || step == stop) {
        if (adapter)
          adapter->merge(dir + "adapter.bin");
        if (tuning) {
          h.magic = 0x464f5234;
          h.scale = 0;
        }
        transfer(ck, h, model, true);
      }
      double sec =
          chrono::duration<double>(chrono::steady_clock::now() - start).count();
      cout << "{\"step\":" << step << ",\"parameters\":" << model.count
           << ",\"trainable\":" << (adapter ? adapter->parameters : model.count)
           << ",\"loss\":" << loss << ",\"validation\":" << val
           << ",\"perplexity\":" << exp(val) << ",\"grad_norm\":" << norm
           << ",\"lr\":" << lr << ",\"tokens\":" << int64_t(step) * h.accum * T
           << ",\"tokens_s\":" << double(step - first) * T * h.accum / sec
           << ",\"loss_scale\":" << max(1.f, h.scale)
           << ",\"overflow_retries\":" << retries
           << ",\"peak_bytes\":" << pool.peak
           << ",\"fragmentation\":" << pool.fragmentation() << "}" << endl;
    }
    ring.sync();
  }
  CU(cudaDeviceSynchronize());
  return 0;
} catch (const exception &e) {
  cerr << "forge: " << e.what() << endl;
  return 1;
}
