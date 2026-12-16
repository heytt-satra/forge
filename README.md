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

7. Exercise a larger shape. At commit 5a9911c concatenate cuda/*.cuh, models/*.cuh, runtime/*.cuh, training/*.cu*, tests/*.py and inference/*.cuh in that order using the shell glob order. Prepare with context 2048. Replace 10000 8 by 3 1 in small.config, then train with FORGE_MB=2048 and stop/interval 3 1. The [scale run](benchmarks/4050-scale.jsonl) reached 12,835,200 parameters and peaked at 1,372,758,016 arena bytes. This is a capacity test, not a completed pretraining run.
8. Add per-output-channel W8A32 and W4A32 inference. Run FORGE_BITS=8 build/forge eval runs/tiny and repeat with 4 and 32. Validation losses were 2.57265, 2.61908 and 2.57659 respectively. The second output is live buddy allocation bytes, excluding driver overhead and free reserved blocks. Quantization runs at load time and preserves the original checkpoint.
9. Run make primitives to exercise inline PTX MMA, odd transpose dimensions, batched multiplication, softmax gradients, layer normalization, cast, overflow detection and top-k. The MMA tile is an isolated experiment. Training still uses the tiled FP32 GEMM. Run make bench with cuBLAS installed to time eleven alternating pairs after warmup. Use BASELINE=path/to/same-runner.csv for a median regression gate of 5%.

10. Compile the Go control plane with go build -o build/gateway ./control-plane. Run go test ./... and launch build/gateway from the repository root. The gateway binds to 127.0.0.1:8787. Use python3 tests/lifecycle.py against an isolated instance to train two examples, deploy INT8 then INT4, check SSE versus non-streaming output, reject an unregistered model and roll back. This changes the local active release.
11. The registry lives under runs/registry. One gateway holds a file lock. A priority FIFO queue dispatches one CUDA training child, preempts lower priorities, and retries failed jobs up to three attempts. Heartbeats use NVIDIA telemetry every three seconds. A single warm inference child accepts one sequence at a time with eight queued slots. A failed candidate leaves the previous process active. Manual promotion tests validation loss (at most 4.5 and at most 0.12 worse than FP32), an eight-token probe (500 ms) and live persistent tensor bytes (64 MiB). These are demo thresholds.

12. Build the React and TypeScript console with make ui (Node 22 and npm). Start build/gateway and open http://127.0.0.1:8787. Select New run, choose a licensed UTF-8 file or the sample, then Open on a ready run and Evaluate & deploy. The Playground sends real completions. Hover over the chart to inspect checkpoints. Telemetry comes from nvidia-smi and /metrics.

![Local workspace with two trained versions](docs/dashboard.png)

13. Reproduce the full optimizer comparison with python tests/reference.py runs/tiny --curve benchmarks/4050-tiny.jsonl. The [nine validation checkpoints](benchmarks/torch-comparison.jsonl) stayed within 0.00001 absolute loss of the independent AdamW run. Compare the [register-tiled results and profiling limitations](docs/kernel-notes.md). There are now 31 CUDA kernel definitions, including standalone primitives.

14. Package the service. The non-root local Docker target passed tests/lifecycle.py on the WSL GPU, including Bearer authentication, streaming, failed deployment isolation and rollback. The Helm chart passed lint and rendering. The controller passed local lifecycle tests. Terraform initialized and validated without provisioning resources. See [operations](docs/operations.md) for build paths, credential handling and deployment prerequisites. GitHub Actions targets an opt-in self-hosted GPU runner only.

15. Roll out a candidate via POST /api/canary/{runID}?bits=8. The gateway sends every fifth eligible non-streamed request for the forge alias to the candidate. Eight successful samples promote it. Decoder failure or a 500 ms deadline reverts it and retries that request on stable. DELETE /api/canary cancels sampling. Explicit model IDs and streaming requests stay pinned to the stable model. Pending canaries are intentionally discarded on restart. The disposable Docker test kills one candidate and verifies automatic fallback, then exercises a successful 40-request rollout and manual rollback.

16. Run the [128-step](benchmarks/4050-code-128.jsonl) and [512-step](benchmarks/4050-code-512.jsonl) experiments on a pinned snapshot of Forge source. The shorter run ended above the 4.5 validation threshold. The longer run reached 3.58079 FP32 and 3.58086 INT8. Register the completed model offline, then start a live INT8 canary. The [four-client sample](benchmarks/4050-inference.json) recorded 100 completions of eight tokens each. Use python3 benchmarks/serve.py to repeat on the currently served version.
