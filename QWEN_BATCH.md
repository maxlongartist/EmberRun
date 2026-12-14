# Qwen4 prompt batching and CUDA experts

EmberRun processes four prompt tokens at a time by default. Rebuild the native library using the [Qwen4 setup instructions](QWEN.md) after upgrading. Keep `iq_layout.h` beside `iq.c`. Use `--batch 1` to run a single token at a time. Both qwen.py and the Qwen4 server accept batch sizes 1 through 4.

During prompt processing each layer reads a packed group once and applies it to up to four input vectors. Attention, per-layer embeddings and recurrent updates still run in sequence. Expert jobs from the same layer run together and return in each token's original route order. A partial batch pads only the matrix products. Padded rows never enter attention or recurrent state.

## Optional CUDA experts

On Windows with CUDA 13, Visual Studio 2022 Build Tools and an SM 8.9 GPU, run the following in Command Prompt.

```bat
build_routed.cmd
set EMBER_TEST_ROUTED=1
python -m unittest test_routed
set OPENBLAS_NUM_THREADS=1
python server.py --qwen first.gguf second.gguf tokenizer_dir --threads 4 --gpu-experts --port 8766
```

The CPU computes routing and, unless offloaded through the dense store, the shared expert. Each layer selects eight routed experts per token. Only missing weights are staged in packed form. The GPU computes gate, up, activation and down projections. The CPU combines results. Expert weights remain mapped from the GGUF on the host. With only `--gpu-experts`, repeated experts still incur transfers.

The CUDA workspace reserves about 42 MiB of device buffers and 41 MiB of pinned host memory, plus the CUDA context and driver overhead. Startup checks for at least 192 MiB of extra free VRAM after accounting for the device buffer. If allocation fails, restart without `--gpu-experts`. The separate `--gpu-mib` limit applies only to the output projection.

### Asynchronous expert evaluation

Rebuild `ember_routed.dll` with `build_routed.cmd` after upgrading. The v4 library owns a nonblocking CUDA stream and pinned input, staging and output buffers. A new cache entry packs gate, up and down into one transfer. Uncached experts are still transferred in groups by operation. The up kernel now applies the activation using the gate output. This saves a kernel launch for each layer.

With the default zero MiB CPU expert cache, the decoder builds an address table for each mapped layer on first use. These tables take 240 KiB on a 64-bit machine for 40 layers. The decoder queues the routed work, computes the shared expert, then waits for the routed results before combining them in route order. One batch can be in flight per store. A nonzero CPU expert cache keeps the original host lookup and worker path to honor that budget.

## Resident weights

Rebuild both DLLs after upgrading. This example uses 6 GiB of weight storage plus workspace, CUDA overhead and display memory. Check free VRAM before starting.

```bat
call build_routed.cmd
call build_dense.cmd
set EMBER_TEST_ROUTED=1
set EMBER_TEST_DENSE=1
python -m unittest test_routed test_dense_gpu
set OPENBLAS_NUM_THREADS=1
python server.py --qwen first.gguf second.gguf tokenizer_dir --threads 4 --gpu-dense 2048 --gpu-cache 4096 --port 8766
```

- `--gpu-dense` reserves 1–4096 MiB for eligible packed matrices. The output projection gets priority. Matrices that do not fit stay on CPU. Use this separately from the split-head option.
- `--gpu-cache` accepts 2–12288 MiB for routed experts and enables CUDA expert evaluation. Zero disables residency. Each packed size has a least-recently-used queue. Every expert needed by the current batch is protected, including hits later in the batch. If all slots are protected, additional weights stream through temporary staging. The dashboard and `/stats` report hit and miss counts, allocated weight bytes and cumulative expert upload bytes.
- Both options default to zero. If allocation fails, reduce the budgets or omit both flags for CPU mode.

[Strata's variable-size expert cache](https://github.com/Niko1221/Strata/blob/53f58154dc32c889d34be7ccd2a0985fc4fa97c7/engine/src/core/expert_cache.cpp#L704) inspired the layout. EmberRun groups layers by the combined packed size of gate, up and down weights. Slots start on 4 KiB boundaries. Each layer contributes an equal slot count before spare space is distributed. Layers of the same size share a pool. Budgets below one full round use a single pool of maximum-size slots. This is an independent implementation.

## Laptop measurements

Windows, Ryzen 7 7840HS, RTX 4060 Laptop, Heretic IQ3_XXS with BF16 per-layer embeddings, four workers and no explicit expert cache. All runs used the CPU output projection. Timing begins after tokenization and runtime setup. The sample is small and the OS page cache was uncontrolled.

| Prompt | CPU batch | Routed experts | Time to first token | Decode tokens/s |
|---|---:|---|---:|---:|
| 15 tokens | 1 | CPU | 8.89 s | 1.59 |
| 15 tokens | 1 | CPU | 8.79 s | 1.56 |
| 15 tokens | 4 | CPU | 5.42 s | 1.59 |
| 15 tokens | 4 | CUDA | 3.94 s | 1.50 |
| 30 tokens | 4 | CPU | 10.98 s | 1.57 |
| 30 tokens | 4 | CUDA | 6.60 s | 1.68 |

The CPU comparison used batch sizes 4, 1, 1, 4 in that order. The first run, including lazy initialization, took 6.53 s. A separate CUDA, CPU, CUDA sequence took 4.91, 5.38 and 3.94 s respectively. The table uses the last CUDA run. The chat comparison started with an empty template cache in each mode. The generated IDs agreed on both prompts. Decode covers only four or seven intervals. The results support faster prompt processing on this machine. They do not establish sustained decode gains.

For a seven-token prefix, batch sizes 1, 2, 3 and 4 produced identical next-token IDs and the same FP32 recurrent state, convolution history, per-layer embedding history and active KV values. Synthetic CUDA tests compare all seven IQ formats to the CPU kernel. Model-wide numerical parity remains unverified.

## Reproduce the probes

Run the first command with and without `--gpu-experts`. Repeat with `--batch 1` for the single-token baseline. The second command checks a chat turn. The third uses a synthetic retrieval prompt at the dense context boundary and may take several minutes.

```sh
python qwen.py first.gguf second.gguf tokenizer_dir --batch 4 --show-ids --tokens 5 \
  --prompt "The quick brown fox jumps over the lazy dog. The capital of France is" \
  --prompt "The quick brown fox jumps over the lazy dog. The capital of France is"
python qwen.py first.gguf second.gguf tokenizer_dir --message "What is the capital of Japan?" --tokens 8 --show-ids
python bench_context.py first.gguf second.gguf tokenizer_dir
```

## Dense context boundary

With `python bench_context.py first.gguf second.gguf tokenizer_dir --gpu-experts` the Heretic IQ3_XXS checkpoint processed all 2,048 positions on the laptop in 500.91 seconds. The prompt named a color at the start and asked for it again after repeated filler. The model predicted token 6105 (“ blue”) from the final position and rejected an attempted 2,049th input position. This was a single synthetic retrieval check. Other work ran on the PC during the probe. Use this result to check the context limit, not to predict typical throughput or retrieval accuracy.

## Verified prompt lookup

Use `--draft 3` with qwen.py or server.py to try up to three proposed tokens at a time. The default is zero. The CLI prints proposal counts and the dashboard displays the last request's accepted and proposed totals. The server records counts in `/stats` without logging the candidate text.

The decoder looks for a matching suffix of 3–12 tokens in the current request. It evaluates the last output token and its proposed continuation together. Every emitted token comes from a greedy model prediction. A mismatch restores the saved state and replays only the inputs up to the correction. A stop token ends the request. Verification uses up to four positions per pass, independent of the prompt batch setting.

This trades memory for potential decode speed. The temporary snapshot includes the recurrent state and active attention history, approximately 65 MiB at short context plus 40 KiB per active position. Rollback can temporarily require a second copy. For prompts with few matches or frequent rejections, keep drafting disabled.

```sh
python qwen.py first.gguf second.gguf tokenizer_dir --draft 3 --tokens 13 --show-ids \
  --message "Repeat exactly: The quick brown fox jumps over the lazy dog."
python verify_qwen.py first.gguf second.gguf tokenizer_dir
```

On the Heretic checkpoint the copy prompt accepted six of six draft tokens and matched the eleven greedy output IDs including the stop token. A raw question fragment accepted one of three proposals and matched all thirteen output IDs. Separate checks deliberately changed each possible proposal position in the first block. All three rollbacks reproduced the same eight-token sequence as greedy decoding. These checks assess output consistency. Throughput during concurrent workloads is not a reliable speed comparison.

## Apple Silicon kernels

On ARM64, NEON handles packed IQ expert products and four-row dense products. Run this comparison on Apple Silicon from the project root.

```sh
cc -std=c11 -O3 -mcpu=native -shared iq.c -o iq.dylib
cc -std=c11 -O3 -mcpu=native -DEMBER_SCALAR -shared iq.c -o /tmp/ember_scalar.dylib
python bench_packed.py /tmp/ember_scalar.dylib
```

One M4 Max run compared the generic C path and NEON on synthetic 512 × 2,048 matrices. The harness alternates build order and measures the median of fourteen five-call samples per build. Each expert call uses one vector and each dense call uses four. Across seven expert formats the speedup ranged from 1.24× to 1.61×. Across five dense formats it ranged from 3.95× to 4.54×. The largest relative L2 difference was below 2e-7. Full-model Mac speed remains unmeasured.

## Grouped CUDA projections

Rebuild with `build_dense.cmd` before using `--gpu-dense` after upgrading. The new DLL entry point accepts up to three matrices in one call. A dedicated nonblocking CUDA stream and reusable pinned input and output buffers let the CPU wait once per group. The dense store is single-owner and uses about 4 MiB of pinned host storage in addition to the weights on the GPU.

- Recurrent QKV and gate projections share one input upload. Attention Q, K and V share another.
- Hyper-connection down and up projections keep the intermediate activation on the device. The shared expert evaluates gate, up, SwiGLU and down in a single group.
- When the group spans the host and device, the decoder runs the individual products. The CPU-only path needs no CUDA installation.

Run the same prompts in a fresh process for each build. Use the same checkpoint, tokenizer, thread count and memory budgets. The command below uses greedy decoding and no speculative drafts.

```bat
python bench_decode.py first.gguf second.gguf tokenizer_dir --gpu-dense 2048 --gpu-cache 4096 --tokens 64
```

The report includes SHA-256 of the generated token IDs as little-endian signed 32-bit integers. Compare the hashes for each prompt before interpreting timing changes. The first request includes lazy weight uploads. Decode speed excludes the first generated token. The overall timer includes generation and state reset, excluding model construction, tokenization, HTTP and display.

### Laptop results for grouped projections

Heretic IQ3_XXS with BF16 PLE, RTX 4060 Laptop and Ryzen 7 7840HS, four workers, 2,048 MiB dense and 4,096 MiB expert cache. One local process per build, previous build first, identical prompt order. All three pairs matched on the first 16 hex digits of the generated token hash. All six responses reached 64 tokens.

| Prompt | ef9feb8 decode tok/s | Grouped decode tok/s | Prior first / total s | Grouped first / total s | Token hash prefix |
|---|---:|---:|---:|---:|---|
| B-tree | 5.132 | 5.792 | 7.646 / 19.924 | 7.340 / 18.221 | 763d9d5abbf4364c |
| Linked lists | 5.280 | 6.056 | 3.297 / 15.232 | 3.095 / 13.505 | e62919bb2741748f |
| Story | 5.343 | 6.025 | 3.365 / 15.159 | 3.245 / 13.704 | 2f5aa590039c0f26 |

Median decode rose from 5.280 to 6.025 tokens/s (+14.1%). The sample is small and run order, page cache and laptop power management can affect timings. GPU activation rounding can also change outputs on other inputs. See the [separate 128-token streaming comparison](COMPARISON.md) for the PolyStrata baseline.

### Asynchronous expert results

Same laptop, model and budgets as the grouped projection test. This time the asynchronous build ran first, followed by c7c3c2c. Each process handled all three prompts locally, using `--tokens 128` with the command above. Each pair produced identical SHA-256 hashes for the 128 generated token IDs. Both runs uploaded exactly 34,826,330,112 bytes of routed weights across the three responses.

| Prompt | c7c3c2c decode tok/s | Async decode tok/s | Prior first / total s | Async first / total s | Token hash prefix |
|---|---:|---:|---:|---:|---|
| B-tree | 5.769 | 6.548 | 7.314 / 29.330 | 7.064 / 26.464 | a2c51cfa452b9a1f |
| Linked lists | 5.997 | 6.663 | 2.969 / 24.152 | 2.868 / 21.934 | 700a5284c7c845e8 |
| Story | 6.077 | 6.879 | 3.152 / 24.054 | 2.961 / 21.426 | adb874dcc5bb1233 |

Median decode improved 11.1% in this run. These results measure the combined change to staging, kernel launches and scheduling. A single pass cannot isolate each contribution or control for thermal drift. The timing run preceded a final per-row route-length validation check and import cleanup. The [PolyStrata comparison](COMPARISON.md) uses a separate streaming client and includes transport latency.

## CUDA hyper-connection mixers

Rebuild with `build_dense.cmd`. The dense store now keeps each eligible mixer's normalization and injection weights on the GPU, charging 160 KiB per mixer to the existing budget. When space is tight the decoder falls back to individual products. The CPU path is unchanged.

The CUDA path normalizes four residual streams, runs down and up projections, computes the mask and injection scales, and combines the streams before returning results. Eligible attention projections consume that mixed vector directly on the same stream. In the [streaming comparison](COMPARISON.md) all 80 trunk mixers used CUDA and 30 chained their next projections. The GPU and host use different reduction orders for some products. Matching the three tested responses does not guarantee identical outputs on other prompts.

Run `set EMBER_TEST_DENSE=1` and `python -m unittest test_dense_gpu` in Command Prompt after building. The tests compare 1–4 rows, with no following projections, a pair of projections or three projections.

## GPU attention and BF16 keys and values

Rebuild the dense library with `build_dense.cmd` before running `--gpu-dense`. The packed Qwen4 decoder can load 512 × 2048 BF16 key and value projections directly into its CUDA store. Each weight is widened to FP32 during the dot product. Other BF16 tensors retain their original handling.

For a full-attention layer with all projections resident, the mixer normalizes queries and keys, applies rotary embeddings, appends keys and values, evaluates causal attention, applies the gate and projects the result back to the residual width in one call. Each token sees only its own position and earlier positions. The CPU still updates residuals. The separate prediction layer retains its own cache.

The dense budget covers both the packed weights and the new cache. Each eligible layer reserves 8 MiB for 2,048 FP32 key and value rows and 2 KiB for normalization weights. The ten layers on Heretic also use 40 MiB for BF16 key and value weights. If the store cannot fit a complete cache, attention runs on the host using any projections that fit on the GPU. A tighter budget can leave fewer dense weights resident elsewhere.

Speculative decoding overwrites rejected rows at their original positions. Snapshots copy only the active prefix. The CUDA test compares the attention output against host attention at the beginning and end of the supported context, including a prefix restore after another request and a budget that fits projections without the cache.

### Comparison with 1b19ca8

Each build ran in a fresh process on the Ryzen 7 7840HS and RTX 4060 Laptop, using Heretic IQ3_XXS with BF16 per-layer embeddings. Use the same three local prompts with `python bench_decode.py first.gguf second.gguf tokenizer_dir --threads 4 --tokens 128 --gpu-dense 2048 --gpu-cache 4096 --mtp 1`. All ten full-attention layers used the new device path.

| Prompt | Previous tok/s | GPU attention tok/s | Previous first / total s | GPU first / total s | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| B-tree | 8.602 | 9.500 | 6.332 / 21.101 | 6.096 / 19.470 | 55 / 71 |
| Linked lists | 9.660 | 10.553 | 2.152 / 15.304 | 1.997 / 14.037 | 61 / 66 |
| Story | 7.848 | 8.604 | 2.381 / 18.569 | 2.107 / 16.872 | 43 / 83 |

Median local decode increased from 8.602 to 9.500 tokens/s (+10.4%). All three SHA-256 hashes of the generated token IDs matched. The new build ran first. Clock speeds, temperature and OS page cache were uncontrolled. This single pass excludes HTTP and cannot establish parity with [PolyStrata streaming results](COMPARISON.md).

## GPU recurrent state

Rebuild with `build_dense.cmd` for the `dense_mixer_v5` interface. Keep `recurrent.cuh` beside `dense.cu`. With `--gpu-dense`, eligible Qwen4 layers now compute the four-tap convolution, query/key normalization, decay and delta update, gated normalization and output projection on the same CUDA stream. The state stays in FP32 between steps. The host handles cache placement and the final expert residual update.

Each layer needs about 0.63 MiB of parameters plus 2.125 MiB for each retained state. With `--mtp 1`, 30 layers use about 146 MiB in addition to their projections. A layer that cannot fit falls back to CPU recurrence. More state can displace other weights under a fixed budget. Check `cuda_recurrent_layers` and `cuda_attention_layers` in `bench_decode.py` to see actual placement.

During MTP verification each possible accepted prefix has its own slot. Committing a prefix selects the corresponding slot without copying the state. Ordinary prompt batches only store the final state. Prefix reuse and lookup drafting still copy snapshots through host memory. The CUDA test checks CPU agreement, all four commit lengths, wraparound, reset, prefix replay and budget fallback.

### Recurrent benchmark

The same RTX 4060 Laptop, Heretic model, prompts and command as the attention test ran first on `841cd74` and then with all 30 recurrent layers on CUDA. Each build ran in a fresh process with the same 2,048 MiB dense and 4,096 MiB expert budgets.

| Prompt | Previous tok/s | GPU recurrence tok/s | Previous first / total s | GPU first / total s | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| B-tree | 9.210 | 10.628 | 6.105 / 19.899 | 5.757 / 17.707 | 55 / 71 |
| Linked lists | 10.430 | 11.583 | 1.886 / 14.067 | 1.852 / 12.816 | 61 / 66 |
| Story | 8.403 | 9.948 | 2.227 / 17.348 | 1.906 / 14.672 | 43 / 83 |

Median decode rose 15.4% from 9.210 to 10.628 tokens/s. Including prompt processing, median throughput rose from 7.38 to 8.72 tokens/s. All three 128-token sequences matched by SHA-256 and draft counts were unchanged. Different reduction orders can affect other prompts. This single pass excludes HTTP and model loading. Run order, thermals and page cache can affect results. A new matched streaming test is still needed for [PolyStrata](COMPARISON.md).

## Expert cache locality

On the three 128-token prompts, the routed and shared expert sublayer accounted for 17.62 of 35.41 seconds spent advancing the decoder in a separate instrumented run of `3a0ac2e`. This includes routing, transfers, GPU work and synchronization. These timings overlap with nested calls and should not be added to them.

Replaying the same expert IDs showed that hot weights were being evicted from small groups even when colder slots existed elsewhere in the same size pool. A single LRU queue per size can reuse any unprotected slot in that pool. The CUDA upload format, slot count and memory budget are unchanged.

Run `python bench_decode.py first.gguf second.gguf tokenizer_dir --threads 4 --tokens 128 --gpu-dense 2048 --gpu-cache 4096 --mtp 1` from a fresh process. Compare `request_cache` for individual prompts and `cumulative_cache` for the whole run. Both include prefill. The transferred counter measures packed expert weight bytes scheduled for upload and excludes other PCIe traffic.

On the same RTX 4060 Laptop and Heretic IQ3_XXS model with BF16 per-layer embeddings, the LRU build ran first and `3a0ac2e` second. Each used a fresh process with 3,632 slots.

| Prompt | Previous tok/s | LRU tok/s | Previous first / total s | LRU first / total s |
|---|---:|---:|---:|---:|
| B-tree | 11.035 | 11.793 | 5.645 / 17.154 | 5.612 / 16.381 |
| Linked lists | 11.925 | 13.002 | 1.811 / 12.461 | 1.719 / 11.486 |
| Story | 9.849 | 11.084 | 1.902 / 14.797 | 1.787 / 13.245 |

The hit rate rose from 80.64% to 89.94% across 176,960 expert jobs. Packed uploads fell from 40.24 to 20.73 GB (−48.5%). Median decode rose from 11.035 to 11.793 tokens/s (+6.9%). Median throughput including prompt processing rose from 8.65 to 9.66 tokens/s (+11.7%). All three generated token hashes and draft acceptance counts matched.

These are local measurements without model loading or HTTP. The prompts also informed cache selection, so the gains need validation on other workloads. The single pass did not control clock speeds, temperature or OS page cache. See the earlier [streaming comparison](COMPARISON.md) for the separate PolyStrata test.

## Paired CUDA mixers

Rebuild the dense DLL with `build_dense.cmd`. After the first chunk places the weights, a fully resident attention or recurrent layer can pass its updated FP32 residual directly to the feed-forward mixer. Each pair now needs one host upload and one stream synchronization. It returns the updated residual, routing input and feed-forward injection scales. Expert evaluation follows the paired call. Layers with incomplete GPU placement retain separate calls.

The CUDA tests compare both paths for one to four rows, requiring exact equality of the residual, routing input and scales. The residual kernel rounds the multiply and add separately to match the host.

### Direct comparison

With the same laptop, model and command as the [cache test](#expert-cache-locality), `75d262b` ran first and the paired build second. Both ran in fresh processes.

| Prompt | Separate tok/s | Paired tok/s | Separate first / total s | Paired first / total s |
|---|---:|---:|---:|---:|
| B-tree | 11.361 | 11.915 | 5.630 / 16.809 | 5.527 / 16.186 |
| Linked lists | 12.747 | 13.353 | 1.707 / 11.670 | 1.743 / 11.254 |
| Story | 11.014 | 11.553 | 1.754 / 13.285 | 1.731 / 12.724 |

Median local decode rose 4.9% from 11.361 to 11.915 tokens/s. Median throughput including prefill rose from 9.63 to 10.06 tokens/s. Token hashes, acceptance counts and expert transfers matched for all three 128-token runs. This was one pass without HTTP. Page cache, temperature and clock speeds were uncontrolled.

## CUDA expert routing

Rebuild with `build_dense.cmd` for `dense_mixer_v5`. Once the trunk weights have been placed, each eligible feed-forward mixer tries to reserve another 2 MiB inside the dense budget for its 256 × 2048 FP32 router. All 40 routers together require 80 MiB. The CPU handles layers that do not fit. Check `cuda_router_layers` in `bench_decode.py` for actual placement.

The GPU reads the feed-forward input directly from the paired mixer. It computes all 256 scores per token, selects eight experts in descending order with lower IDs first on ties, and normalizes their probabilities. The same download carries the eight IDs, eight probabilities and the score gap between eighth and ninth. For gaps at or below 0.0001 or nonfinite scores the host repeats routing on the same input. This threshold is a heuristic. Floating-point reduction order can change probabilities and rankings on other inputs.

An untimed replay of the three prompts after the timed run checked 21,480 routing decisions against the CPU calculation for the same input rows. All eight IDs matched in order for every decision after 55 host fallbacks. This checks routing within the new build. The generated token hashes provide a separate check against the previous build.

### Router benchmark

On the same Ryzen 7 7840HS and RTX 4060 Laptop with Heretic IQ3_XXS and BF16 per-layer embeddings, the GPU router ran first, followed by the untimed audit and then `9352b59` in a fresh process. Both timed runs used the [cache benchmark command](#expert-cache-locality), with 2,048 MiB for dense weights, 4,096 MiB for expert caching and MTP width one.

| Prompt | CPU routing tok/s | GPU routing tok/s | CPU first / total s | GPU first / total s |
|---|---:|---:|---:|---:|
| B-tree | 11.680 | 12.227 | 5.616 / 16.489 | 5.270 / 15.657 |
| Linked lists | 13.263 | 14.291 | 1.686 / 11.261 | 1.550 / 10.437 |
| Story | 11.692 | 12.299 | 1.762 / 12.624 | 1.628 / 11.954 |

Median local decode increased 5.2% from 11.692 to 12.299 tokens/s. Including prompt processing, throughput rose from 10.14 to 10.71 tokens/s. All 40 routers fit. All three 128-token hashes, expert cache counts and draft acceptance counts matched. These are single-pass measurements without HTTP, with uncontrolled clock speeds, temperature and page cache. The [streaming comparison](COMPARISON.md) predates GPU routing.
