# Forge

Train a decoder from scratch, quantize it and release it behind a streaming API on one NVIDIA GPU. Forge runs its own C++17 and CUDA math, allocation and reverse-mode differentiation. PyTorch is confined to independent reference tests.

**Local prerelease · Linux x86-64 / Ubuntu WSL2 · Tested on an RTX 4050 Laptop GPU with 6 GiB VRAM**

[Model card](docs/model-card.md) · [API](docs/api.md) · [Operations](docs/operations.md) · [Kernel measurements](docs/kernel-notes.md) · [Acceptance record and roadmap](docs/coverage.md)

![Forge showing the live 12.84M model and its GPU measurements](docs/dashboard.png)

## Run the packaged model

The private release contains Linux binaries compiled for sm_89, a built dashboard and the 12.84M code experiment. Use Ubuntu 24.04 with Python 3.11 or newer, a compatible NVIDIA driver and nvidia-smi on PATH. Run from a writable directory. No API key or paid provider is needed for the default loopback service.

```sh
sha256sum -c SHA256SUMS
tar xzf forge-linux-x86_64-sm89.tar.gz
cd forge
./start.sh
```

Open [the dashboard](http://127.0.0.1:8787). On Windows with Ubuntu WSL2 the included Start-Forge.ps1 launches the same binaries. The API starts with the INT8 code model. Stop the process with Ctrl+C. Files under runs are private local state.

```sh
curl -fsSN http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"forge","messages":[{"role":"user","content":"int "}],"max_tokens":8,"stream":true}'
```

This small model is a systems test. It can emit invalid code. It is not trained to follow instructions. Review the [model card](docs/model-card.md) before interpreting outputs or comparing loss figures across corpora.

## Build from the private source repository

Use Git, Make, GCC, CUDA Toolkit 12.8 with nvcc, Python 3.11+, Go 1.24 and Node 22.16 with npm. The architecture flag defaults to 89. Use a supported value of at least 80 for the standalone PTX tests. Use the source checkout for build and test commands.

```sh
git clone https://github.com/heytt-satra/forge.git
cd forge
make ARCH=89 gateway ui
./build/gateway
```

1. Open New run. Choose the 31K decoder and the bundled CC0 sample, or upload licensed UTF-8 text. For the 12.84M code preset use at least 8 KiB of non-repetitive text.
2. Inspect the loss chart, validation statistics and GPU telemetry. Open a ready run in Playground and choose INT8, INT4 or FP32.
3. Select Evaluate & deploy. A candidate must pass measured quality, live allocation and latency thresholds. A second candidate may use a 20% canary. The previous release stays available for rollback.
4. Try a short prefix in Playground. The service accepts an OpenAI-style chat-completions subset. Monitor the Prometheus endpoint at /metrics.

## Reproduce the experiments

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install torch numpy --index-url https://download.pytorch.org/whl/cpu
pip install PyYAML
make train
make check
python tests/recovery.py
make sanitize primitives bench
go test -race ./control-plane
python tests/operator_test.py
```

For the full local verification sequence run `bash tests/verify.sh`. The benchmark requires cuBLAS. Keep a controlled-runner CSV outside the checkout and set BASELINE to its path to fail on a median slowdown greater than 5%. A full clone is required for the historical code experiment.

```sh
bash benchmarks/code.sh
# Stop the gateway before acquiring its registry lock.
python3 training/register.py runs/code-512
./build/gateway
```

Use a new run directory for a new experiment. Config fields are width, attention heads, KV heads, FFN width, layers, vocabulary size, context, optimizer steps, accumulation, peak learning rate and seed. FORGE_MB sets a power-of-two arena in MiB. FORGE_SPILL=1 permits a bounded additional managed allocation. Spill tests deliberately exhaust the arena instead of the physical GPU.

## Measured results

| Check | Result on this machine |
|---|---|
| Tiny training | 31,328 parameters, 200 steps, held-out loss 6.033 to 2.577 |
| Numerical parity | Every tiny-model gradient checked. All nine validation checkpoints within 0.00001 of the PyTorch run |
| Code training | 12,835,200 parameters, 512 steps, 131,072 token presentations, held-out loss 5.863 to 3.581 |
| Cached decoding | Zero maximum logit difference on the tiny 32-prefix check |
| Inference | INT8 code model, four loopback clients, 100 requests, eight tokens each, 557 tokens/s and 69.1 ms p95 |
| Failure handling | Killed trainer resumed. Corrupt checkpoint rejected. Pool overflow exercised. Killed canary retried on stable |
| Deployment validation | Local Docker GPU lifecycle passed. Helm rendered, Terraform validated and controller logic tested without a live cluster |

The 33 CUDA kernel definitions include standalone experiments. The FP32 register-tiled 1024-square kernel measured 39% of cuBLAS on the recorded run. This release does not meet the larger-shape 80% target. See the [full scope and open targets](docs/coverage.md).

## Technologies and boundaries

| Layer | Implementation |
|---|---|
| Compute | C++17, CUDA 12.8, shared-memory tiling, inline PTX MMA test, buddy allocator, pinned staging, eager tensor tape |
| Model | Python byte BPE and SHA-256 manifests, decoder-only GQA, RoPE, RMSNorm, SwiGLU, AdamW, W8A32 and W4A32 serving |
| Control plane | Go HTTP, Linux child processes, durable local queue, single-writer flock, JSON registry, SSE, canary and rollback |
| Console | React 19, TypeScript, Vite, SVG loss curves, Lucide icons |
| Validation | PyTorch CPU, NumPy, Compute Sanitizer, CUDA events, cuBLAS, Go race detector, PyYAML |
| Operations | Docker, Compose, Kubernetes TrainingJob controller, Helm, Terraform, opt-in self-hosted GitHub Actions, Prometheus text metrics and alert rules |

No paid cloud resources are needed or provisioned. The native control plane starts on loopback. Do not expose it to untrusted clients. Production multi-tenant security, multi-host training and a managed external MLOps stack remain open work.

## Step-by-step build journal

1. Establish a private repository, isolate generated data and credentials, identify the GPU and exercise the Linux driver from WSL2. Use a seeded, bounded workload before attempting to scale. The initial machine has CUDA driver access, NVIDIA compute capability 8.9 and a shared laptop power budget.

2. Define release evidence up front. A decreasing training loss alone cannot establish correct derivatives. Compare the whole gradient vector against an independent implementation, replay a checkpoint, and check device accesses before adding serving infrastructure.

3. Build the CUDA runtime. Allocate one buddy pool per process, reuse blocks on one ordered stream, and attach reverse operations to a tensor tape. The decoder uses RoPE, grouped-query causal attention, RMSNorm and SwiGLU. The first allocation smoke test constructed 31,328 parameters on the RTX 4050.

4. Fit byte BPE on the first 90% of an original CC0 text fixture. Store a SHA-256 manifest, a chronological validation suffix, and little-endian token IDs. Repeatedly sample windows from the training prefix with a step-derived seed.

5. Train with microbatch accumulation, global norm clipping, cosine decay and AdamW. Publish a checksummed temporary file by rename after each validation. Restart with the same configuration and data to resume. The exact format is local to the Linux x86-64 build.

6. Verify derivatives and recovery. On the 4050, the 200-step [raw run](benchmarks/4050-tiny.jsonl) took validation cross-entropy from 6.033 to 2.577. Maximum absolute gradient difference against CPU PyTorch was 1.34e-7 in one run. The killed-process replay differed by at most 2.12e-6 across parameters and moments. Atomic reductions can change summation order. Compute Sanitizer memcheck reported zero errors on the dump path. The 32-prefix KV comparison had zero maximum logit difference.

7. Exercise a larger shape. At commit 5a9911c concatenate cuda/*.cuh, models/*.cuh, runtime/*.cuh, training/*.cu*, tests/*.py and inference/*.cuh in that order using the shell glob order. Prepare with context 2048. Replace 10000 8 by 3 1 in small.config, then train with FORGE_MB=2048 and stop/interval 3 1. The [scale run](benchmarks/4050-scale.jsonl) reached 12,835,200 parameters and peaked at 1,372,758,016 arena bytes. This is a capacity test, not a completed pretraining run.

8. Add per-output-channel W8A32 and W4A32 inference. Run FORGE_BITS=8 build/forge eval runs/tiny and repeat with 4 and 32. Validation losses were 2.57265, 2.61908 and 2.57659 respectively. The second output is live buddy allocation bytes, excluding driver overhead and free reserved blocks. Quantization runs at load time and preserves the original checkpoint.

9. Run make primitives to exercise inline PTX MMA, odd transpose dimensions, batched multiplication, softmax gradients, layer normalization, cast, overflow detection and top-k. The MMA tile is an isolated experiment. Training still uses the tiled FP32 GEMM. Run make bench with cuBLAS installed to time eleven alternating pairs after warmup. Use BASELINE=path/to/same-runner.csv for a median regression gate of 5%.

10. Compile the Go control plane with go build -o build/gateway ./control-plane. Run go test ./... and launch build/gateway from the repository root. The gateway binds to 127.0.0.1:8787. Use python3 tests/lifecycle.py against an isolated instance to train two examples, deploy INT8 then INT4, check SSE versus non-streaming output, reject an unregistered model and roll back. This changes the local active release.

11. The registry lives under runs/registry. One gateway holds a file lock. A priority FIFO queue dispatches one CUDA training child, preempts lower priorities, and retries failed jobs up to three attempts. Heartbeats use NVIDIA telemetry every three seconds. The original single-sequence decoder is retained as a reference. The current service batches up to eight sequences. A failed candidate leaves the previous process active. Manual promotion tests validation loss (at most 4.5 and at most 0.12 worse than FP32), an eight-token probe (500 ms) and live persistent tensor bytes (64 MiB). These are demo thresholds.

12. Build the React and TypeScript console with make ui (Node 22 and npm). Start build/gateway and open http://127.0.0.1:8787. Select New run, choose a licensed UTF-8 file or the sample, then Open on a ready run and Evaluate & deploy. The Playground sends real completions. Hover over the chart to inspect checkpoints. Telemetry comes from nvidia-smi and /metrics.

13. Reproduce the full optimizer comparison with python tests/reference.py runs/tiny --curve benchmarks/4050-tiny.jsonl. The [nine validation checkpoints](benchmarks/torch-comparison.jsonl) stayed within 0.00001 absolute loss of the independent AdamW run. Compare the [register-tiled results and profiling limitations](docs/kernel-notes.md). There are now 31 CUDA kernel definitions, including standalone primitives.

14. Package the service. The non-root local Docker target passed tests/lifecycle.py on the WSL GPU, including Bearer authentication, streaming, failed deployment isolation and rollback. The Helm chart passed lint and rendering. The controller passed local lifecycle tests. Terraform initialized and validated without provisioning resources. See [operations](docs/operations.md) for build paths, credential handling and deployment prerequisites. GitHub Actions targets an opt-in self-hosted GPU runner only.

15. Roll out a candidate via POST /api/canary/{runID}?bits=8. The gateway sends every fifth eligible non-streamed request for the forge alias to the candidate. Eight successful samples promote it. Decoder failure or a 500 ms deadline reverts it and retries that request on stable. DELETE /api/canary cancels sampling. Explicit model IDs and streaming requests stay pinned to the stable model. Pending canaries are intentionally discarded on restart. The disposable Docker test kills one candidate and verifies automatic fallback, then exercises a successful 40-request rollout and manual rollback.

16. Run the [128-step](benchmarks/4050-code-128.jsonl) and [512-step](benchmarks/4050-code-512.jsonl) experiments on a pinned snapshot of Forge source. The shorter run ended above the 4.5 validation threshold. The longer run reached 3.58079 FP32 and 3.58086 INT8. Register the completed model offline, then start a live INT8 canary. The [four-client sample](benchmarks/4050-inference.json) recorded 100 completions of eight tokens each. Use python3 benchmarks/serve.py to repeat on the currently served version.

17. Train with Tensor Cores and selective recomputation. Use a fresh directory, for example `make prepare RUN=runs/mixed` then `FORGE_PRECISION=fp16 FORGE_RECOMPUTE=1 build/forge train runs/mixed`. FP16 and BF16 use inline PTX for aligned projections and their two adjoints. Master weights, accumulation, normalization, evaluation and optimizer state stay FP32. Unaligned projections fall back to FP32. The new header retains v2 reads and records precision and scaling for v3 resume. Run `python3 tests/precision.py` for a four-layer gradient comparison, peak arena comparison, overflow replay and mismatched-resume rejection.

    Both [FP16](benchmarks/4050-fp16.jsonl) and [BF16](benchmarks/4050-bf16.jsonl) completed 200 tiny-model steps. Deliberately starting FP16 at scale 16777216 forced five retries on step one. The [126M capacity test](benchmarks/4050-126m-context.jsonl) used the code corpus, models/large.config with two steps and accumulation one, FORGE_MB=4096, FORGE_PRECISION=bf16 and FORGE_RECOMPUTE=1. Two 2048-token steps fit in 3,503,202,304 arena bytes while the 12.84M service remained online.

18. The [126M BF16 experiment](benchmarks/4050-126m-512.jsonl) ran 512 steps at context 256 on the same pinned code split. Its final validation loss was 3.68637 versus 3.58079 for the 12.84M model. The smaller model stays deployed. To reproduce, copy the code run's two token files and manifest to a new directory, write `768 24 8 2048 20 320 256 512 1 0.00015 42` to config and run `FORGE_MB=4096 FORGE_PRECISION=bf16 FORGE_RECOMPUTE=1 build/forge train DIR 512 64`. Allow 3 GiB for checkpoint replacement.

19. Decode variable-length batches with an eight-token page table per sequence. Each tick admits waiting requests by priority, shares full immutable prompt pages, drops cancelled sequences and emits one token for each active slot. The cache evicts least-recently-used unreferenced pages. Run `MEMCHECK=1 python3 tests/paged.py runs/tiny` to compare against the original decoder. All three precision modes matched across 210 randomized batches and passed memcheck. The [four-client replay](benchmarks/4050-paged.json) recorded 1,340 generated tokens/s and 29.9 ms p95 versus 557 and 69.1 ms in the earlier session. These are laptop measurements taken at different times.

20. Split a batch across local CUDA workers with `make prepare RUN=runs/ring` and `python3 distributed/launch.py runs/ring --world 2 --devices 0`. The accumulation count is global and must be at least the worker count. Each rank owns a distinct subsequence of microbatches. A Linux shared-memory ring performs reduce-scatter and all-gather with futex barriers. Rank zero broadcasts the clipping norm and writes checkpoints. On rank failure, the launcher stops the remaining children, creates a new shared mapping and restores the last committed step. Use `--kill-once` in a fresh test run to exercise recovery.

    The two- and three-process tests on a single 4050 agreed with single-process weights and moments to within 1.2e-7 absolute error over 30 steps. This host-staged collective needs four bytes per parameter per worker in /dev/shm plus a small header. Separate GPU indices can be supplied as a comma-separated list. Physical multi-GPU and NCCL comparisons remain unverified.

21. Validate the operator against real control-plane binaries. Point KUBEBUILDER_ASSETS at a verified envtest v1.32.0 directory containing kube-apiserver, etcd and kubectl, then run `python3 tests/kubernetes.py` with Helm, OpenSSL and PyYAML. It uses loopback, one-time credentials, an isolated kubeconfig and temporary storage. Reconciliation created one owned Job across two passes. RBAC denied Secrets and the API rejected a changed specification. The controller now accepts fp32, fp16 or bf16 and enables recomputation.

    The ephemeral API has no kubelet. The Job remained Pending there. I separately ran the exact captured command, arguments and environment in an offline non-root Docker container with the WSL GPU. All 200 steps finished at 2.57659 validation loss. Set FORGE_CAPTURE_JOB=1 to save the admitted container description in build/job.json.

22. Fine-tune Q and V projections with `python3 training/tune.py adapt runs/tiny training/corpus.txt runs/lora --rank 4 --steps 60`. Only 448 of 31,328 parameters train. The run stores the factors, a merged inference checkpoint, source and artifact digests, frozen tokenizer, split and loss history. NumPy reconstructed all weights from the base and factors. Both evaluation paths gave 2.57666373, slightly worse than the original. Neither the base nor the deployed model changed.

    To distill the packaged code model into the tiny architecture, run `python3 training/tune.py distill runs/registry/c7fcc3fcb7aba2dc runs/registry/c7fcc3fcb7aba2dc/source runs/student --steps 100`. The CUDA loss averages next-token and frozen-teacher cross-entropies at temperature one. The 100-step student reached 4.58984 on its own 32-token validation windows. Both tuning paths passed Compute Sanitizer on short runs. Use fresh directories and trusted local checkpoints. Version 4 exports can be evaluated, quantized and served. They cannot resume training.

23. Enable small-batch CUDA Graph replay with `FORGE_GRAPHS=1 ./build/gateway`. Forge captures one execution per row count from one to eight, reuses a dedicated 8 MiB scratch arena on a single stream and reads new page metadata before each launch. Larger prefills and managed-memory spill mode stay eager.

    Repeat the [paired comparison](benchmarks/4050-graphs.json) with `python3 benchmarks/graphs.py runs/registry/c7fcc3fcb7aba2dc`. On this 4050, four INT8 sequences of 16 tokens took 28.89 ms median eager and 19.01 ms with graphs. Both paths returned identical tokens. Thirty alternating pairs after six warm-ups gave a median paired change of −33.09% with a bootstrap 95% interval of −36.58% to −28.44%. This measures the native worker including pipe I/O, excludes capture and HTTP, and describes this session only.

24. Serve multiple versions concurrently. After deploying a stable release, use `POST /api/models/{id}?bits=4` on another ready run. List resident versions with `GET /v1/models`, pass an exact ID to chat and drain with `DELETE /api/models/{id}`. Two additional models may be loaded if admission and release checks pass. Restart clears these optional selections. The disposable Docker test sent 18 calls across the alias and two IDs with six concurrent clients, unloaded the secondary, checked that it returned 404, killed a canary and verified fallback and promotion.

25. Rebuild the dashboard from its lockfile with Node 22.16. The 0.2.0 release updates Vite to 7.3.8 and refreshes esbuild. Run `cd dashboard && npm ci && npm audit && npm run build`. The dependency audit returned zero known findings after the update. This check covers the npm dependency tree only.
