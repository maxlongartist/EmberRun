# Prompt batching and speculative verification

EmberRun reads a tile once and applies it to up to 16 prompt tokens before moving on. Q/K/V share one quantized input and gate/up share another. Four-token kernels reuse row loads, rotary factors are computed once per position, and attention still processes positions in causal order. The prefix of the model file within the weight budget uses a read-only memory mapping with an allocation fallback. File-backed pages may be evicted by the OS. The budget excludes working buffers, KV state, Python and filesystem caches.

## Time to first token

Median of three interleaved launches of each build, same machine and weights, prior decoder from d490bf8. We asked for four threads. At 32 MiB both versions stream with one thread. Each run used 118 prompt tokens and 32 generated tokens. All output IDs matched the prior build in each comparison. This measures process launch through the first token, excluding tokenization and import. Lower is better.

| Machine | Pack | Budget | Previous | Batched | Speedup |
|---|---|---:|---:|---:|---:|
| Ryzen 7 7840HS | Q8 | 32 MiB | 3286 ms | 594 ms | 5.53× |
| Ryzen 7 7840HS | Q4 | 32 MiB | 2711 ms | 850 ms | 3.19× |
| Ryzen 7 7840HS | Q8 | 130 MiB | 514 ms | 289 ms | 1.78× |
| Ryzen 7 7840HS | Q4 | 130 MiB | 688 ms | 403 ms | 1.70× |
| M4 Max | Q8 | 32 MiB | 1054 ms | 203 ms | 5.20× |
| M4 Max | Q4 | 32 MiB | 672 ms | 256 ms | 2.62× |
| M4 Max | Q8 | 130 MiB | 161 ms | 74 ms | 2.18× |
| M4 Max | Q4 | 130 MiB | 159 ms | 90 ms | 1.77× |

For streamed Q8 the logical reads across the whole request fell from 15.20 GB to 3.98 GB. Steady decode moved from 30.0 to 32.0 tok/s on Windows and 107.1 to 104.0 tok/s on Mac. Most of the improvement comes before the first token. Real storage speed, file cache state, context and system load matter.

## Optional prompt lookup

Use `--draft 4` to propose up to four tokens copied from a matching suffix of length 3–8 in the most recent 2,048 tokens. The target model verifies the candidates together. The first mismatch emits the target's prediction and discards the rest. Subsequent forward passes overwrite rejected KV slots before they can affect attention. No additional model is required. This supports greedy generation only. It defaults to off because a low hit rate wastes computation.

Median decode tok/s at 32 MiB over three trials with 64 output tokens per request. Each pair compares ordinary greedy decoding against four-token lookup in the current build. All returned IDs matched within each pair.

| Machine | Pack | Poem, off → on | Repetitive sequence, off → on |
|---|---|---:|---:|
| Ryzen 7 7840HS | Q8 | 35.0 → 33.4 | 30.6 → 33.1 |
| Ryzen 7 7840HS | Q4 | 41.0 → 49.6 | 39.4 → 70.3 |
| M4 Max | Q8 | 108.0 → 111.8 | 107.7 → 110.7 |
| M4 Max | Q4 | 159.5 → 216.1 | 140.1 → 216.3 |

Q4 remains experimental. The benchmark compares a pack to itself and says nothing about its accuracy against FP32. Different builds may produce different continuations.

## Reproduce

Build the previous revision with the same flags and its matching headers. Use a clean temporary source directory for it. From the current checkout with both default packs available on Apple Silicon, run

```sh
ref=$(mktemp -d)
git archive d490bf8 ember.c kernels.h workers.h | tar -x -C "$ref"
cc -O3 -mcpu=native -ffp-contract=off -pthread "$ref/ember.c" -o "$ref/reference" -lm
cc -O3 -mcpu=native -ffp-contract=off -pthread ember.c -o ember -lm
python bench_batch.py "$ref/reference"
python bench_draft.py
python -m unittest -v
```

For Windows build both with the x86-64-v3 command in the README. The scripts print both the output length and paired measurements. Use `--batch 1` to isolate single-token prompt processing in the current build. Use `EMBER_NO_MAP=1` to exercise the allocation fallback. Neither switch restores the old kernels.
