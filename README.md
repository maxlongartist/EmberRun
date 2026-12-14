# EmberRun

**CPU inference for SmolLM2-135M-Instruct with a configurable resident weight budget.** A C11 decoder with optional parallel matrix kernels runs the transformer. Python loads checkpoints, tokenizes prompts and provides a local chat endpoint. No GPU or PyTorch is required for generation.

**Experimental Qwen4 support** — [Run Qwen4 completions and single-turn chat](QWEN.md) with seven packed IQ expert formats. See the [same-checkpoint comparison with PolyStrata](COMPARISON.md). Packed CPU mode cut peak working set from 14,682 to 6,178 MiB in a four-request test. Rebuild iq.c before running this mode. It requires a specific two-file GGUF layout.

**Faster prompt processing** — The decoder now batches up to 16 prompt tokens automatically. On a 118-token Q8 prompt at a 32 MiB weight budget, median time to first token fell from 3.29 s to 0.59 s on a Ryzen 7 7840HS. [Measurements and reproduction steps](BATCH.md) separate startup gains from decode speed. Both run.py and server.py accept `--batch 1` through `--batch 16` and optional `--draft 4` for verified prompt lookup on repetitive text. Rebuild the native executable after updating.

**CPU update** — [Benchmarks and build instructions](CPU.md) cover AVX2, AVX-512 VNNI and Apple Silicon dot products. Use `--resident 130 --threads 4` for parallel generation with either pack.

**Qwen4 performance** — [Four-token prompt batching and optional CUDA experts](QWEN_BATCH.md) reduced first-token latency in short laptop tests. The CPU path is the default. [CUDA dense weights and expert caching](QWEN_BATCH.md#resident-weights) are opt-in. On a Ryzen 7 7840HS with an RTX 4060 Laptop GPU, [native recurrent batches](QWEN.md#native-recurrent-batches) with one-token prediction reached a median 7.84 tokens/s across three 128-token responses. Rebuild both CUDA DLLs after upgrading. The dashboard streams Qwen4 responses and tracks cache usage. [Embedded multi-token prediction](QWEN.md#embedded-multi-token-prediction) is available for the merged Heretic checkpoint. [128-token benchmarks](COMPARISON.md) show a substantial gap to PolyStrata.

## SmolLM2 checkpoint support

| Input | Tested | How it runs |
|---|---|---|
| [GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | Q4_K_M with Q4_K, Q5_0, Q6_K, Q8_0 and F32 tensors | Reads named tensors and reverses the GGUF rotary layout for Q and K |
| [MLX](https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-8bit) | Single-file 8-bit affine, group size 64 | Unpacks uint32 weights with per-group scales and biases. 4-bit affine has synthetic unpack tests only |
| [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | BF16 Safetensors | Reads a single model.safetensors with config.json |
| EmberRun | Q8 and experimental Q4 | C decoder reads the packed file directly |

The formats above use the SmolLM2-135M decoder with tied embeddings and its original tokenizer. Arbitrary GGUF architectures, sharded SmolLM2 checkpoints, adapters and MLX Metal execution remain unsupported. Use trusted files.

Pass a GGUF file or an MLX directory to `--model`. The first load converts in row chunks to a content-addressed file in `weights/cache`. Later launches hash the input again and reuse the conversion. Imports use Q8 by default even for lower-bit sources. Repacking can increase disk space and cannot recover lost precision. Allow 130 MiB per Q8 cache entry or 81 MiB per Q4 entry. The runtime memory setting does not limit conversion, tokenizer or filesystem cache memory.

## Quick start

Use Python 3.12 and a little-endian CPU. From the checkout on macOS or Linux, build the decoder and fetch the shared tokenizer.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cc -std=c11 -pthread -O3 -ffp-contract=off ember.c -lm -o ember
mkdir -p weights
base=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main
curl -fLsS "$base/tokenizer.json" -o weights/tokenizer.json
```

For optimized local builds add `-mcpu=native` on Apple Silicon or `-march=native` on x86. Select any of the following sources. All three use the same tokenizer.

### GGUF

```sh
curl -fLsS https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf -o weights/test.gguf
python run.py --model weights/test.gguf "What is the capital of France?"
```

### MLX directory

```sh
mkdir -p weights/mlx
for f in config.json model.safetensors; do
  curl -fLsS "https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-8bit/resolve/main/$f" -o "weights/mlx/$f" || exit 1
done
python run.py --model weights/mlx "Write a short poem about clouds."
```

### Original BF16 weights and benchmarks

```sh
for f in config.json model.safetensors; do
  curl -fLsS "$base/$f" -o "weights/$f" || exit 1
done
shasum -a 256 -c SHA256SUMS || exit 1
python pack.py
python pack.py --quant q4
python run.py --bench --tokens 24
python run.py --quant q4 --resident 32 --tokens 24
```

### Windows

Use a Python environment named `env` with the same requirements and weights layout. For x86-64-v3 compatible machines the tested cross-build used Zig.

```powershell
zig cc -target x86_64-windows-gnu -march=x86_64_v3 -O3 -ffp-contract=off ember.c -o ember.exe
.\EmberRun.cmd --model weights/test.gguf --resident 32
.\EmberRun.cmd --model weights/mlx --resident 130
```

## Local inference monitor

After packing a model, start `python server.py --resident 130 --threads 4` or run `Dashboard.cmd` on Windows. Open [the local dashboard](http://127.0.0.1:8765/). Choose a pack and output limit, then run a prompt. No frontend install, account or external analytics are required.

The dashboard polls GET /stats every two seconds while visible. It counts successful chat completions from this server, including API clients. The chart covers the most recent 30 requests. The table holds 60. Session totals reset on server restart. History excludes prompts and answers. The latest reply stays in the page until replaced or reloaded. Metrics update after completion. Time to first token includes decoder startup and prompt processing. Decode speed is the number of tokens after the first divided by elapsed time from first to last. A single token has no decode rate. The memory and thread settings are limits, not measured hardware usage.

Optional [CUDA and Metal Q8 projection](GPU.md) is available for experiments. The CPU is the default.

## Local chat

Run `python server.py --model weights/test.gguf --resident 130` or substitute the MLX directory. Without a source the server lists available default packs created by pack.py. The OpenAI-style subset supports GET /v1/models and POST /v1/chat/completions, text only, greedy generation, one request at a time. The limit is 512 generated tokens and 4096 total tokens per request. Each request starts a fresh decoder. The unauthenticated server binds to loopback, checks Host and rejects foreign browser origins and disables request logging. Keep it local. Stop with Ctrl+C.

```sh
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m-q8","messages":[{"role":"user","content":"Explain gravity."}],"max_tokens":48}'
```

## Precision and memory

**Start with Q8.** Q4 cuts packed weight size from 129.2 to 80.3 MiB. On the original 16-input, 24-output France prompt, Q4 reduced logical reads from 3.98 to 1.98 GB with 32 MiB of resident weights. The OS may cache the entire file.

Across four short prompts with the current M4 Max build, Q8 matched the FP32 reference top token at 87/96 positions and Q4 at 56/96. The previous fast-math build scored 94/96 and 50/96 respectively. Each check conditions the reference on that build's generated prefix, so the positions can differ between builds. This measures token agreement, not factual accuracy. Q4 remains experimental.

## Design and tests

[Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) inspired bounded staging. [PolyStrata](https://github.com/simplexai-labs/PolyStrata) inspired keeping frequently accessed weights in the faster tier. EmberRun uses a fixed resident prefix to keep the tied embedding and early layers in memory while the remaining dense matrices stream through a 394,240-byte tile.

Q8 uses one FP32 scale per row. Q4 packs groups of 32 signed values into 16 bytes plus one FP32 scale. Both use dynamic INT8 matrix inputs, integer dot products, FP32 accumulation across scales and per-head INT8 KV blocks. KV memory grows by 12,240 bytes per position up to 8192 positions. The C decoder takes token IDs via stdin.

After preparing all sources above, run `shasum -a 256 -c IMPORTS.sha256` and `python -m unittest -v`. Tests cover memory-budget parity, input rejection, MLX unpacking, atomic conversion, real imports and HTTP requests. The real import test skips if either fixture is absent. Optional FP32 checks use torch 2.15.0 and transformers 4.57.6 with `python verify.py q8` or `python verify.py q4`. Model files are excluded from the repository.

## MoE research

The [Qwen4 expert probe](EXPERTS.md) exercises a byte-limited cache against real packed weights with synthetic input. The [experimental Qwen4 decoder](QWEN.md) now runs all 40 layers for raw completions and one user turn.
