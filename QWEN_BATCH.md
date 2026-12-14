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

The CPU computes routing and shared expert outputs. Each layer stages the selected eight experts per token in packed form and sends them to the GPU. The GPU computes gate, up, activation and down projections. The CPU combines results. Expert weights remain mapped from the GGUF on the host. With only `--gpu-experts`, repeated experts still incur transfers.

The CUDA workspace reserves about 42 MiB of device buffers and 41 MiB of pinned host memory, plus the CUDA context and driver overhead. Startup checks for at least 192 MiB of extra free VRAM after accounting for the device buffer. If allocation fails, restart without `--gpu-experts`. The separate `--gpu-mib` limit applies only to the output projection.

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
- `--gpu-cache` accepts 2–12288 MiB for routed experts and enables CUDA expert evaluation. Zero disables residency. The cache protects all experts in the current batch and halves frequency counters every 2,048 layer calls. The dashboard and `/stats` report hit and miss counts, allocated weight bytes and cumulative expert upload bytes.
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
