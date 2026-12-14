# Experimental Qwen4 completions and one-turn chat

EmberRun can finish a sentence on CPU with the SC117 35B-A3B IQ3_XXS checkpoint. This is a research decoder for checking individual layers and measuring bottlenecks. Output quality varies. For example, a prompt about France produced “ Paris. The capital of” while the equivalent Japan prompt returned a blank to fill in. Independent token and logit parity remains unverified.

## What you need

- A trusted, prepared `qwen4exp` trunk GGUF with 40 layers, 256 routed experts per layer and eight active experts. The tested layout uses the Strata trunk and the matching original second GGUF shard containing `per_layer_token_embd.weight`.
- Alternatively, pass the original merged first shard and matching second shard. Tested on Heretic IQ3_XXS with BF16 PLE. EmberRun views the fused projection rows in place, uses the extra MTP layer only when requested and handles IQ1_S directly. This layout follows the [Strata GGUF split conventions](https://github.com/Niko1221/Strata).
- The matching tokenizer directory containing `vocab.json` and `merges.txt`. EmberRun uses byte-level BPE with a vocabulary sanity check. Only the fixed thinking-off template has been exercised. Tokenization can differ from the original tokenizer, particularly on multilingual input.
- Substantial free host memory. The packed default keeps most dense weights in mapped GGUF pages. Allow room for those pages, recurrent state and temporary buffers. A zero expert cache still uses the OS page cache. The SmolLM2 resident budget does not apply.

Install the Python dependencies with `python -m pip install -r requirements.txt`. Rebuild the native library after upgrading. Packed decoding now requires the conv_window and delta_window entry points. Build it from the project root using a compiler with C11 and `_Float16` support. Choose one command for your target.

```sh
# Apple Silicon
cc -std=c11 -O3 -mcpu=native -shared iq.c -o iq.dylib
# Linux
clang -std=c11 -O3 -march=native -fPIC -shared iq.c -o iq.so
# Windows x86-64-v3 with AVX2
zig cc -target x86_64-windows-gnu -march=x86_64_v3 -O3 -shared iq.c -o iq.dll
```

## Run

Replace the three paths below with your own files. These examples use a single BLAS thread to avoid oversubscribing the CPU.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest test_iq test_qwen
python qwen.py trunk.gguf table.gguf tokenizer_dir --prompt "The capital of France is" --tokens 5
python server.py --qwen trunk.gguf table.gguf tokenizer_dir --port 8766 --threads 4
```

On Windows run `QwenDashboard.cmd trunk.gguf table.gguf tokenizer_dir` for the server. Open [the local dashboard](http://127.0.0.1:8766) or submit a completion directly.

```sh
curl http://127.0.0.1:8766/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-sc117-iq3","prompt":"The capital of France is","max_tokens":5}'
```

Requests run serially. Each resets prompt history, attention and recurrent state. The server retains weights between requests. Use `--expert-cache` on the server or `--cache-mib` on the CLI to reserve a maximum payload in MiB for packed expert copies. Both default to zero.

The decoder combines per-layer embeddings, hyper-connections, recurrent delta layers, short dense attention, routed experts and a shared expert. It evaluates at most 2,048 positions (the tested indexer top-k) and predicts one final token. Prompt plus requested output must fit in 2,049 tokens, with 1–512 output tokens via HTTP. Greedy raw completions and one user message with thinking disabled are supported. Set `"stream": true` for server-sent events on either Qwen4 endpoint. Add `"stream_options": {"include_usage": true}` for final token counts. The web client shows prompt progress and confirmed text as it arrives. Long-context sparse attention and multi-turn chat remain future work. KV buffers grow geometrically. A synthetic history test covers all 2,048 slots. A real completion with 132 repeated words followed by a five-token prompt crossed the old limit and took 78.9 seconds to first token. The [2,048-position retrieval probe](QWEN_BATCH.md#dense-context-boundary) also passed on the Heretic checkpoint.

## Single-turn chat

Use `--message "What is the capital of Japan?"` instead of `--prompt` or send one user message to `/v1/chat/completions`. See [request examples and PolyStrata comparison](COMPARISON.md). The merged layout advertises `qwen4-merged-iq3`. The prepared trunk advertises `qwen4-sc117-iq3`. The browser mode selector offers text completion and single-turn chat.

The first chat saves a snapshot of only the constant system and user-role prefix, before reading any user text. Later calls restore a private copy. This adds approximately 65 MiB of state per running chat server. Raw completions do not need this cache.

## Embedded multi-token prediction

The original two-shard Heretic checkpoint includes a Q4_K prediction block at layer 40. Set `--mtp 1`, `--mtp 2` or `--mtp 3` on qwen.py, server.py or bench_decode.py to enable it. The default is off. Use packed mode and omit `--draft`. Trunks lacking the embedded layer can still use prompt lookup with `--draft`.

```bat
python bench_decode.py first.gguf second.gguf tokenizer_dir --tokens 128 --gpu-dense 2048 --gpu-cache 4096 --mtp 1
python server.py --qwen first.gguf second.gguf tokenizer_dir --threads 4 --gpu-dense 2048 --gpu-cache 4096 --mtp 1
```

The predictor combines the next token embedding with each of the four target residual streams. It uses its own attention cache, shared expert and eight routed Q4_K experts. The output projection is shared with the target model. The target checks the entire proposed window. Only the verified prefix and the target's correction or bonus token are emitted. Draft counters count all proposals, including the unused suffix after a mismatch.

The decoder saves convolution history, per-layer embedding history and recurrent state at possible rejection points. The buffers are reused within the request and released on reset. Allow about 64 MiB of extra host memory per draft position plus attention storage. Prediction weights use the remaining dense budget and fall back to host products. Each request recomputes the first user-dependent prediction pair outside the cached system prefix.

### Laptop measurements

On the RTX 4060 Laptop with the Ryzen 7 7840HS, each test used four workers, 2,048 MiB of dense storage and a 4,096 MiB expert cache. The [previous greedy baseline](QWEN_BATCH.md#asynchronous-expert-results) and the new one-token predictor each generated 128 tokens per prompt. All three pairs matched on the full SHA-256 of the generated token IDs.

| Prompt | Greedy tok/s | MTP 1 tok/s | Accepted / proposed | MTP first / total seconds |
|---|---:|---:|---:|---:|
| B-tree | 6.548 | 7.418 | 55 / 71 | 7.047 / 24.172 |
| Linked lists | 6.663 | 8.596 | 61 / 66 | 2.666 / 17.449 |
| Story | 6.879 | 6.748 | 43 / 83 | 2.642 / 21.469 |

Median decode was 7.418 tokens/s with MTP versus 6.663 in the earlier run. Generation slowed slightly on the story. A separate three-token run on the B-tree prompt accepted 78 of 146 proposals, matched the greedy hash and reached 6.666 tokens/s. Wider windows can waste verification work on discarded tokens. These were separate runs on the same laptop with uncontrolled clocks and page cache. Compare against the default on your workload before enabling MTP. Matching these prompts does not establish general equivalence because batched floating-point operations can round differently.

The [Strata prediction chain](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/q4lite/q4_mtp.hpp) and [PolyStrata's GGUF implementation](https://github.com/simplexai-labs/PolyStrata/blob/main/engine/src/poly/qwen4.cu) informed this implementation. EmberRun follows the merged checkpoint's per-stream normalization and concatenated embedding and hidden-state projection.

## Native recurrent batches

The packed decoder handles one to four tokens per C call for the four-tap convolution and the recurrent delta update. The delta kernel completes each head across all rows before moving to the next head. It reads the shared query and key vectors directly and saves only the intermediate states needed to roll back speculative tokens. The expanded reference decoder retains the sequential NumPy implementation.

After compiling iq.c, run `python -m unittest test_window` to compare outputs, convolution history and every speculative checkpoint against single-token updates. The tests cover batch sizes one through four and reject invalid or overlapping checkpoint buffers.

### Comparison with 2b668fd

For both builds, run the 128-token benchmark command above with `--mtp 1`. Each build ran once on the same RTX 4060 Laptop and Ryzen 7 7840HS using Heretic IQ3_XXS with BF16 per-layer embeddings. The previous build ran first. All three output hashes and proposal counts matched. Times are local, excluding HTTP, startup and tokenization.

| Prompt | Previous tok/s | Native batch tok/s | Previous first / total s | Native first / total s | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| B-tree | 7.200 | 7.836 | 7.263 / 24.909 | 6.769 / 22.982 | 55 / 71 |
| Linked lists | 8.176 | 9.029 | 2.832 / 18.373 | 2.273 / 16.344 | 61 / 66 |
| Story | 6.735 | 7.385 | 2.897 / 21.758 | 2.467 / 19.672 | 43 / 83 |

Median decode increased from 7.200 to 7.836 tokens/s (+8.8%). The three requests totaled 65.040 seconds before and 58.998 seconds after. Treat this as a small sample. Run order, cache warmth and clock speeds were uncontrolled, and a brief CPU kernel test ran during the baseline process.

## Prompt batching and expert offload

The default prompt batch is four tokens. See [measurements and CUDA expert setup](QWEN_BATCH.md) for the optional `--gpu-experts` and `--draft 3` modes, real-checkpoint verification and Apple Silicon kernel timings.

## Optional Windows CUDA projection

With CUDA 13, Visual Studio 2022 Build Tools and an SM 8.9 GPU, run `build_q6.cmd`. Set `EMBER_TEST_CUDA=1` and run `python -m unittest test_q6` to compare mixed and full GPU products with dequantized NumPy weights. Add `--gpu-mib 64` to qwen.py or server.py with `--qwen`. The default is zero. This option requires packed mode.

The budget covers contiguous Q6_K output rows, up to 398 MiB for the whole head. CUDA context, vectors and driver allocations are extra. The loader checks for 192 MiB of remaining headroom after context initialization and fails if memory is insufficient. CPU workers compute remaining rows concurrently.

On an RTX 4060 Laptop with a 64 MiB budget, the four prompts below matched all 20 CPU token IDs. Median decode was 1.66 tokens/s versus 1.64 CPU-only. The difference is too small to recommend enabling CUDA by default. The full head was tested on synthetic weights only.

## Earlier packed CPU measurements with single-token prefill

The default uses native Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS matrix products for large dense and shared weights, a fused recurrent update and preallocated attention history. Add `--expanded` to qwen.py for the previous FP32 dense and NumPy recurrence path. Both paths use packed routed experts.

Run this twice, adding `--expanded` on the second launch. Allow extra memory for the comparison.

```sh
python qwen.py trunk.gguf table.gguf tokenizer_dir --batch 1 --show-ids --tokens 5 \
  --prompt "The capital of France is" --prompt "The capital of France is" \
  --prompt "The opposite of hot is" --prompt "A short story about a dog"
```

Measured on a Windows Ryzen 7 7840HS with four workers and a zero MiB explicit expert cache. Each mode ran in a separate process. The packed run went first. All 20 generated IDs matched across the two modes, including the repeated prompt. This checks regression against EmberRun only.

| Metric | Expanded | Packed |
|---|---:|---:|
| Dense and shared cache payload | 8,708 MiB | 208 MiB |
| Windows private bytes after last request | 9,702 MiB | 1,182 MiB |
| Peak working set across four requests | 14,682 MiB | 6,178 MiB |
| First prompt time to first token | 32.52 s | 3.58 s |
| Repeated prompt time to first token | 2.97 s | 2.79 s |
| Median of four decode rates | 1.50 tok/s | 1.64 tok/s |

Private bytes measure committed private memory. Working set includes resident file mappings and can grow as more experts are touched. The payload figures count cached arrays, excluding packed views. Timing starts after runtime setup and tokenization. Each rate covers four decode steps. OS caches were uncontrolled and the sample is small.

## Earlier dashboard measurements with expanded weights

Two consecutive dashboard API calls on a Ryzen 7 7840HS running Windows, four workers, no explicit expert cache, five input tokens and five generated tokens each.

| Request | First token | Subsequent decode |
|---|---:|---:|
| First after server startup | 33.31 s | 1.42 tokens/s |
| Repeated prompt | 3.17 s | 1.34 tokens/s |

First-token timing starts after tokenization and includes lazy weight expansion. OS file caches were uncontrolled. Each decode rate covers just four tokens. These are smoke tests.

To isolate the expert sublayer run `python moe.py trunk.gguf --threads 4 --mib 16 --repeat 5` with one BLAS thread. The native kernel reads packed IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S blocks using [gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) codebooks. On a repeated synthetic vector the warmed layer-zero median was 6.878 ms with packed parallel products and 531.763 ms with serial dequantization and NumPy products. This comparison includes parallelism and avoids repeatedly materializing routed weights. It applies only to the expert sublayer.

All 40 expert sublayers produced finite values. Layers 0, 1, 2, 3 and 8 covered all six formats, selected identical experts and had relative L2 output errors below 4.4e-7 against the Python reference. Both paths share routing and shared-expert logic.
