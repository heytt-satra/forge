# Why one kernel is not enough

A 16 by 16 CTA gives each thread one output. It handles narrow sequence batches without wasteful padding and lets reverse-mode multiplication read transposed operands. At large square sizes it spends too much of the inner loop loading operands for a single accumulator.

The second implementation assigns 256 threads a 64 by 64 block. A thread keeps a four by four result in registers. Each inner iteration consumes four row values and four column values for sixteen FMAs. Transposing the first tile into shared memory changes the access pattern. Padding that tile to a stride of 65 addresses bank conflicts. Synchronization still occurs on both sides of every shared tile.

The dispatch requires aligned dimensions and at least 256 rows and columns. A single decoding token would leave most of a large tile idle. The forward kernel therefore retains the general implementation for that case. Backpropagation retains the transposed general kernels. Inline PTX m16n8k16 is verified separately with exact, nonuniform, integer-valued FP16 operands. The FP32 comparison does not silently substitute lower precision.

## Measurement protocol

Run `make bench` on a quiet GPU. After warmup, alternate which implementation runs first in each of eleven pairs. Use CUDA events for twenty products per sample. Compare row-major products with reversed operands under pedantic SGEMM and reject errors above 1e-4. Report the median Forge duration and the median paired throughput ratio. These laptop measurements include power-state variance and are unsuitable for admission to a controlled-runner baseline.

| Square FP32 | Original median | Dispatch median | New paired throughput vs cuBLAS |
|---:|---:|---:|---:|
|128|0.01468 ms|0.01546 ms|95.9%|
|384|0.20469 ms|0.06093 ms|48.3%|
|1024|2.85686 ms|0.95575 ms|39.0%|

[Original samples](../benchmarks/4050-gemm.csv) and [dispatch samples](../benchmarks/4050-register.csv) were collected in different sessions. The unchanged 128 path varied by more than 5%. Its MAD was 0.00256 ms on the second run. Do not infer a speedup there. The larger shapes still fall short of the 80% target. A reasonable next experiment is double-buffering tiles and profiling occupancy on a host with counters enabled.

## Profiling limitations

Nsight Compute returned ERR_NVGPUCTRPERM. Nsight Systems 2024.6.2 reported a driver version mismatch and captured runtime calls without GPU kernel rows. No SASS or roofline findings are claimed. With an enabled host, profile a scratch run as follows.

```sh
make prepare
nsys profile --trace=cuda --sample=none -o build/step build/forge dump runs/tiny
nsys stats --report cuda_gpu_kern_sum build/step.nsys-rep
ncu --set full -o build/step build/forge dump runs/tiny
cuobjdump --dump-sass build/forge > build/forge.sass
```
