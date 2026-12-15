# Forge

A single-GPU laboratory for training and serving decoder-only language models. The first target is a 6 GiB RTX 4050 under Ubuntu on WSL2. All model arithmetic runs in our C++/CUDA process. Python handles corpus preparation and independent reference checks.

## Build journal

1. Establish a private repository, isolate generated data and credentials, identify the GPU and exercise the Linux driver from WSL2. Use a seeded, bounded workload before attempting to scale. The initial machine has CUDA driver access, NVIDIA compute capability 8.9 and a shared laptop power budget.
2. Define release evidence up front. A decreasing training loss alone cannot establish correct derivatives. Compare the whole gradient vector against an independent implementation, replay a checkpoint, and check device accesses before adding serving infrastructure.

## Engineering rules

Keep data out of Git. Record the corpus digest, architecture, split, seed, step and optimizer state. Keep the evaluation suffix out of tokenizer fitting. Treat nonfinite results as failures. Compare performance only on controlled machines. A successful local run does not certify a production deployment.

3. Build the CUDA runtime. Allocate one buddy pool per process, reuse blocks on one ordered stream, and attach reverse operations to a tensor tape. The decoder uses RoPE, grouped-query causal attention, RMSNorm and SwiGLU. The first allocation smoke test constructed 31,328 parameters on the RTX 4050.

4. Fit byte BPE on the first 90% of an original CC0 text fixture. Store a SHA-256 manifest, a chronological validation suffix, and little-endian token IDs. Repeatedly sample windows from the training prefix with a step-derived seed.
5. Train with microbatch accumulation, global norm clipping, cosine decay and AdamW. Publish a checksummed temporary file by rename after each validation. Restart with the same configuration and data to resume. The exact format is local to the Linux x86-64 build.
6. Verify derivatives and recovery. On the 4050, the 200-step [raw run](benchmarks/4050-tiny.jsonl) took validation cross-entropy from 6.033 to 2.577. Maximum absolute gradient difference against CPU PyTorch was 1.34e-7 in one run. The killed-process replay differed by at most 2.12e-6 across parameters and moments. Atomic reductions can change summation order. Compute Sanitizer memcheck reported zero errors on the dump path. The 32-prefix KV comparison had zero maximum logit difference.

## Reproduce the GPU experiment

Use Linux or WSL2, NVIDIA driver access, CUDA 12.8 with nvcc, GCC, Make and Python 3.11. Set ARCH to your device architecture (default 89). Only the independent tests need NumPy and CPU PyTorch.

```sh
make train
python3 -m venv .venv
. .venv/bin/activate
pip install numpy torch --index-url https://download.pytorch.org/whl/cpu
make check
python tests/recovery.py
make sanitize
```

Use a fresh RUN path for a fresh experiment. Config fields are width, query heads, KV heads, FFN width, depth, vocabulary, context, optimizer steps, accumulation, maximum learning rate and seed. The larger configs require more data and memory. FORGE_MB sets a power-of-two device arena in MiB. FORGE_SPILL=1 permits another arena's worth of CUDA managed overflow. Pool exhaustion tests do not exhaust the entire device. The tiny fixture proves execution and is unsuitable for real text generation.
