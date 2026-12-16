# Forge Code 12.84M

This is a decoder for testing numerical kernels, memory management, scheduling and model releases. Use short source prefixes such as `int ` or `for (`. It has no instruction tuning. Outputs are experimental text and may be syntactically invalid or reproduce training snippets. Never execute a completion automatically.

## Data and evaluation

The fixture was built from source written for this repository, at commit c07ee5f. The exact glob and ordering are in [the build script](../benchmarks/code.sh). No external corpus, user upload or pretrained weights were used. The source has 73,094 bytes. A 90% byte split precedes BPE fitting. Byte-level BPE learns up to 64 merges on the training prefix. It produces 44,917 training IDs and 4,996 validation IDs. The held-out loss averages the first sixteen complete 256-token windows. No claim is made for unseen projects, downstream task accuracy or independence between validation windows.

The model has eight blocks, width 384, twelve query heads, four KV heads, head width 32, FFN width 1,024 and 320 vocabulary entries. Input embeddings and output weights are separate. Position encoding uses RoPE. Each block has two pre-normalized residual branches, RMSNorm, grouped-query attention and a SwiGLU feedforward layer.

## Results

The 512-step run used 131,072 token presentations, sampling overlapping training windows with replacement. It used FP32, a 0.0003 peak learning rate, cosine decay to 10%, AdamW, global gradient norm clipping at 1.0 and seed 42. Its peak buddy allocation was 424,947,712 bytes. This excludes reserved free blocks and the CUDA context.

| Weight format | Held-out loss | Live arena bytes after evaluation |
|---|---:|---:|
| FP32 | 3.580790 | 72,388,608 |
| INT8 | 3.580858 | 18,642,944 |
| INT4 | 3.592037 | 9,664,512 |

The deployment gate selects INT8 for the packaged model. Evaluation uses a persistent-byte limit of 64 MiB, which the unquantized model exceeds. Loading still reads an FP32 checkpoint and allocates a 512 MiB arena before quantizing. A 2,048-token capacity test used the same parameter dimensions in a separate three-step experiment.

## Interpreting release evidence

The first 128-step run ended at 4.582 validation loss. A separate longer run achieved the release threshold. These experiments used the same validation split, so the split has been used for model selection. There is no independent test corpus. The 31K decoder has a different dataset and tokenizer. Its perplexity is not a suitable head-to-head comparison.

A four-client loopback benchmark after five warmups generated 800 tokens over 100 requests. Median end-to-end latency was 55.4 ms, p95 was 69.1 ms and p99 was 75.9 ms. Requests each generated eight tokens. The original service processed one sequence at a time. Repeating that workload with paged continuous batching yielded 22.34 ms median, 29.88 ms p95 and 38.77 ms p99 in a different laptop session. See [the raw observations](../benchmarks/4050-paged.json). The eight-sample canary catches gross failures. It provides little statistical power for rare events. With zero failures in eight independent trials, the one-sided 95% binomial upper bound on failure probability is about 31%. Real requests may be correlated.

## Larger model comparison

The 126,352,128-parameter BF16 decoder saw the same 131,072 token presentations at context 256. Its final FP32 evaluation loss of 3.68637 exceeded the deployed loss of 3.58079. It also exceeded the persistent allocation gate after INT8 packing. The 2,048-token capacity run lasted only two steps. These experiments show that the model fits on this GPU. They do not establish a scaling law or production model quality.
