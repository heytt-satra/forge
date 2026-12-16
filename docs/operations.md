# Local operations and cluster packaging

## Cost boundary

The default host is one Linux or WSL2 machine. There is no hosted database, external model provider, paid runner, cloud VM, bucket or public endpoint. Hardware, electricity and connectivity are still required. The Terraform module targets an explicitly selected existing Kubernetes context. No Terraform apply has been performed. Do not use a metered Kubernetes context or dynamic disks if you need zero provider spend.

## Local service

From an Ubuntu 24.04 checkout, build with Make, nvcc 12.8, Go 1.24, Python 3.11 or newer and Node 22.16. The prebuilt Windows workspace can use Start-Forge.ps1 with Ubuntu WSL2. Compile again if changing GPU architecture. The default process is loopback only and trusts local processes. Set a high-entropy FORGE_TOKEN to require Bearer authentication. Do not expose plaintext HTTP to a network. Use a TLS proxy and access control when hosting remotely.

The dashboard and API share one origin. A data directory is local, private machine state. Back up runs/registry while stopped. It contains plaintext uploads, BPE manifests, training histories, optimizer states and the active release pointer. The service uses atomic renames and a single-writer lock. It cannot promise durability on power loss or correctness on shared filesystems without flock and atomic rename semantics. Retain the source, manifest, exact config, tool versions and Git revision with each production experiment. Checkpoint hashes detect accidental corruption and do not authenticate untrusted models.

## Containers

Build the full image with BuildKit using `docker build -f infrastructure/docker/Dockerfile --build-arg ARCH=89 -t forge:local .`. BuildKit skips the local artifact stage. For a legacy daemon, first compile the binaries and UI, then run `bash infrastructure/docker/local-build.sh`. That path packages a narrow allowlist of release files into an Ubuntu runtime. It requires compatible Linux binaries and does not recompile them. Neither path copies the registry or Git history.

Run `bash infrastructure/docker/check.sh` for a disposable loopback-only test. It generates a temporary token, uses a random port, exercises two deployments and removes the container. For a persistent Linux instance with NVIDIA Container Toolkit, export FORGE_TOKEN and run `docker compose -f infrastructure/docker/compose.yaml up -d --no-build` after building. Stop the native service if port 8787 is occupied. Compose keeps its own named registry volume. The WSL test path uses /dev/dxg and the read-only host WSL driver libraries when no NVIDIA container runtime is installed.

## Kubernetes

The chart supplies a v1alpha1 TrainingJob CRD, a namespaced reconciliation controller with minimal RBAC, and an optional single GPU workspace. A Job gets one NVIDIA resource and no API token. Reconciliation checks owner UIDs, uses a stable name derived from the parent UID, marks status via optimistic concurrency, and lets Kubernetes garbage collection handle deletion. Immutability makes every changed specification a new experiment. Automatic retries use the same output directory. Use a trusted namespace. Users allowed to create Jobs or edit the controller image are privileged.

1. Use an existing GPU-enabled cluster with the NVIDIA device plugin, an available local image or immutable registry reference, and an existing storage setup. Render first with `helm template forge infrastructure/helm/forge --include-crds --set gateway=false`.
2. Create the forge namespace and two pre-provisioned claims there. The read-only forge-datasets claim holds corpus.txt from this revision. The writable forge-checkpoints claim retains jobs by UID. For parallel jobs use storage supporting concurrent mounts. The controller accepts only pinned SHA-256 files directly under the input claim.
3. On a single-GPU cluster install the operator alone with `helm upgrade --install forge infrastructure/helm/forge -n forge --set gateway=false`. Apply infrastructure/kubernetes/example.yaml to that namespace. Inspect `kubectl -n forge get ftj,jobs,pods`. A gateway instance would otherwise reserve the only GPU.
4. To install the gateway, provision a Secret named forge-api with key token of at least 24 random characters, and a storage class for the registry PVC. Select gateway=true. Access the internal service with a localhost port-forward. The gateway registry and controller outputs remain separate. The 126M preset uses a 4 GiB arena with recomputation. It has only been capacity-tested at context 2048.
5. The alternative Terraform module pins its Helm provider and requires explicit kubeconfig and context variables. It defaults to the operator alone. Do not manage the same release with two tools.

## Metrics and change management

Prometheus on the same host can use observability/prometheus.yml. Supply a protected credentials file for authenticated deployments. Grafana can chart forge_gpu_util_percent, forge_gpu_memory_used_mib, forge_training_validation, forge_ttft_p95_ms and forge_latency_p99_ms. The gateway retains at most 512 recent completion timings. Counters reset on restart. The examples use no remote monitoring services.

CI is opt-in. A dedicated self-hosted Linux x64 runner with label forge-gpu needs the build toolchain, PyTorch CPU, NumPy, PyYAML, CUDA memcheck, cuBLAS, Helm, Terraform, Docker with GPU access and Trivy. Only enable FORGE_ENABLE_RUNNER after isolating the runner from personal files and unsafe contributors. FORGE_ARCH selects the GPU. FORGE_BASELINE points to a trusted CSV outside the checkout. Trivy fails on fixable high or critical findings. No hosted runner fallback or automatic public image push is configured.
