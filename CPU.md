# CPU backends

For a short local chat on a machine with 130 MiB to spare for weights, try four threads and Q8.

```sh
python run.py "Explain gravity in one sentence." --resident 130 --threads 4
python server.py --resident 130 --threads 4
```

The CLI and server accept 1–8 total threads. The default is one. Extra workers are active only when the full packed model fits the requested budget. Use a single thread to conserve battery. Workers poll during inference to avoid waking up hundreds of times per token. The decoder releases them at process exit. Each worker computes independent rows with no cross-thread floating-point reduction. Streaming still uses one thread and avoids redundant seeks on sequential file reads.

## Measurements

SmolLM2-135M-Instruct, original BF16 pack source, 130 MiB weight budget, single sequence. Median decode tokens/s across three launches per setting. The prompt above was capped at 32 generated tokens. The Q8 runs emitted 24 tokens on Windows and 26 on macOS. Q4 ran to the cap. Rates exclude process startup, prefill and the first generated token. No GPU offload.

| CPU and kernel | Pack | Previous code, 1 thread | New, 1 thread | New, 2 threads | New, 4 threads |
|---|---|---:|---:|---:|---:|
| Ryzen 7 7840HS, AVX2 | Q8 | 104.2 | 211.2 | 211.0 | 236.8 |
| Ryzen 7 7840HS, AVX2 | Q4 | 57.1 | 92.4 | 139.0 | 174.1 |
| Ryzen 7 7840HS, AVX-512 VNNI | Q8 | 101.7 | 220.2 | — | 247.1 |
| Ryzen 7 7840HS, AVX-512 VNNI build | Q4 | 56.5 | 78.5 | — | 143.0 |
| Apple M4 Max, ARM dot product | Q8 | 430.5 | 383.6 | 517.9 | 764.3 |
| Apple M4 Max, ARM dot product | Q4 | 77.7 | 318.7 | 548.0 | 664.9 |

Each comparison used the old decoder from b29dfc2 rebuilt with floating-point contraction disabled. Windows used a v3 reference for both comparisons. Every candidate matched its reference token for token within each comparison. Different machines and flags can change output. An earlier fast-math Windows comparison diverged, so fast math is excluded here. AVX-512 VNNI accelerates Q8 only. Q4 still uses the 256-bit path in that build. These are short runs on shared machines. Small differences may be noise. In particular, single-thread Mac Q8 was slower than the previous implementation. Q4 agreement remains experimental.

## Reproduce

Prepare both packed models as described in the README. Use the same compiler and flags for the reference and candidate. For Apple Silicon run the following from the project root.

```sh
git show b29dfc2:ember.c > /tmp/ember-reference.c
cc -std=c11 -O3 -ffp-contract=off -mcpu=native -pthread /tmp/ember-reference.c -o /tmp/ember-reference -lm
cc -std=c11 -O3 -ffp-contract=off -mcpu=native -pthread ember.c -o ember -lm
cc -O3 -mcpu=native test_kernels.c -o /tmp/check-kernels
/tmp/check-kernels
python bench_cpu.py --baseline /tmp/ember-reference
```

For Windows use the README build command with the corresponding input and output filenames. For an optional VNNI build replace `-march=x86_64_v3` with `-march=x86_64_v4 -mavx512vnni`. Only run that binary on a CPU and OS supporting those instructions. Select an alternate executable using `python bench_cpu.py --binary ember-512.exe --baseline reference.exe --threads 1 4`. Kernel selection is compile-time. The portable C path remains available without architecture-specific flags on systems lacking those extensions.

The kernel test compares 10,000 deterministic vector pairs for each format against integer reference arithmetic, including Q8 boundary values. Run the Python test suite separately for text generation, input validation, API and importer coverage.
