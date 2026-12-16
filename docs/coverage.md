# Acceptance record

This is the single-GPU prerelease. The following distinctions matter when planning further work.

| Area | Verified here | Remaining |
|---|---|---|
| CUDA | custom FP32 forward/backward, allocation and spill tests, integrated FP16 and BF16 PTX MMA, INT8/INT4 weight-only serving, per-shape CUDA Graphs | Persistent kernels, multi-GPU collectives |
| Numerical correctness | Whole-vector tiny-model gradients, 200-step PyTorch comparison, KV equivalence, memcheck on dump and primitives | More architectures and dtypes, sanitizer coverage of every path, independent large-model validation |
| Throughput | Alternating SGEMM pairs, 5% median gate, loopback serving samples | Stable 80% cuBLAS across selected shapes, controlled power, Nsight hardware counters and matched serving baselines |
| Training | 31K, 12.84M and 126.35M from scratch, Q/V LoRA and distillation, 2,048-token shape exercised, clipping, accumulation, same-host data parallel ring, learning-rate schedule, AdamW, resumable moments | Beyond 512 steps at 126M, resumable adapter tuning, physical multi-GPU measurements |
| Service | Durable local queue, priority preemption, model replacement, bounded requests, streaming, paged KV cache, continuous batching, prefix sharing, automatic canary fallback | Speculative decoding, concurrent production model catalog, pretrained import, gRPC |
| Deployment | Non-root local Docker target on WSL GPU, Helm installation on an ephemeral API and real controller reconciliation, Terraform validation, opt-in self-hosted workflow | Live kubelet GPU placement, distributed leases, full source image and CI security scan validation |
| Operations | Local SHA-256 manifests, registry, Prometheus endpoint, alert definitions, React dashboard, NVIDIA telemetry | External MLflow, DVC, MinIO, PostgreSQL, Argo, Grafana provisioning, DCGM, OpenTelemetry, eBPF and NUMA profiling |

## Development order

1. Reproduce gradients, loss, recovery and inference on a clean checkout. Keep regression fixtures as models grow.
2. Use a controlled runner with counters enabled for register pressure, arithmetic intensity and memory traffic. Validate FP16 accumulation and dynamic scaling independently before changing training defaults.
3. Stress page eviction and bounded scheduling under sustained load. Compare throughput and tail latency at identical prompt lengths, sequence lengths, sampling and concurrency.
4. Add a second physical GPU when available. Exercise collective correctness, distributed leases, data sharding and rank failure recovery before benchmarking against NCCL.
5. Add an isolated Kubernetes environment and durable external metadata when needed. Test failure domains, credentials, backup restore and tenant isolation before allowing network access.
