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

The CPU computes routing and shared expert outputs. Each layer stages the selected eight experts per token in packed form and sends them to the GPU. The GPU computes gate, up, activation and down projections. The CPU combines results. Expert weights remain mapped from the GGUF on the host. Repeated experts still incur transfers.

The CUDA workspace reserves about 42 MiB of device buffers and 41 MiB of pinned host memory, plus the CUDA context and driver overhead. Startup checks for at least 192 MiB of extra free VRAM after accounting for the device buffer. If allocation fails, restart without `--gpu-experts`. The separate `--gpu-mib` limit applies only to the output projection.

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
