#pragma once
#include "../training/state.cuh"

namespace forge {
// One CUDA stream, one outstanding launch. Every shape borrows the same
// private scratch arena. The arena never backs weights or the KV page table.
// Dynamic tokens, positions, slot ownership and page IDs live in metadata
// populated before replay. Only the row count changes the launch topology.
class DecodeGraphs {
  struct Entry {
    cudaGraphExec_t exec = nullptr;
    float *result = nullptr;
    ~Entry() {
      if (exec)
        cudaGraphExecDestroy(exec);
    }
  };
  std::unique_ptr<Pool> scratch;
  Entry shapes[8];

public:
  DecodeGraphs() {
    const char *opt = getenv("FORGE_GRAPHS");
    if (opt && std::string(opt) == "1" && !getenv("FORGE_SPILL"))
      scratch = std::make_unique<Pool>(8);
  }
  bool accepts(int rows) const { return scratch && rows >= 1 && rows <= 8; }
  float *launch(Decoder &model, Layout layout, int *ids, int rows,
                Cache &cache) {
    Entry &entry = shapes[rows - 1];
    if (!entry.exec) {
      Tape capture(*scratch, false);
      capture.layout = layout;
      cudaGraph_t graph = nullptr;
      CU(cudaStreamBeginCapture(cudaStreamPerThread,
                                cudaStreamCaptureModeThreadLocal));
      try {
        auto out = model.forward(capture, ids, rows, 0, &cache);
        entry.result = out.x();
      } catch (...) {
        cudaStreamEndCapture(cudaStreamPerThread, &graph);
        if (graph)
          cudaGraphDestroy(graph);
        throw;
      }
      CU(cudaStreamEndCapture(cudaStreamPerThread, &graph));
      auto status = cudaGraphInstantiate(&entry.exec, graph, 0);
      cudaGraphDestroy(graph);
      CU(status);
    }
    CU(cudaGraphLaunch(entry.exec, cudaStreamPerThread));
    return entry.result;
  }
};
} // namespace forge
