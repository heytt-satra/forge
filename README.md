# Forge

A single-GPU laboratory for training and serving decoder-only language models. The first target is a 6 GiB RTX 4050 under Ubuntu on WSL2. All model arithmetic runs in our C++/CUDA process. Python handles corpus preparation and independent reference checks.

## Build journal

1. Establish a private repository, isolate generated data and credentials, identify the GPU and exercise the Linux driver from WSL2. Use a seeded, bounded workload before attempting to scale. The initial machine has CUDA driver access, NVIDIA compute capability 8.9 and a shared laptop power budget.
2. Define release evidence up front. A decreasing training loss alone cannot establish correct derivatives. Compare the whole gradient vector against an independent implementation, replay a checkpoint, and check device accesses before adding serving infrastructure.

## Engineering rules

Keep data out of Git. Record the corpus digest, architecture, split, seed, step and optimizer state. Keep the evaluation suffix out of tokenizer fitting. Treat nonfinite results as failures. Compare performance only on controlled machines. A successful local run does not certify a production deployment.

3. Build the CUDA runtime. Allocate one buddy pool per process, reuse blocks on one ordered stream, and attach reverse operations to a tensor tape. The decoder uses RoPE, grouped-query causal attention, RMSNorm and SwiGLU. The first allocation smoke test constructed 31,328 parameters on the RTX 4050.
