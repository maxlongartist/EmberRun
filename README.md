# EmberRun

**CPU inference for SmolLM2-135M-Instruct with a configurable resident weight budget.** A single-threaded C11 decoder runs the transformer. Python loads checkpoints, tokenizes prompts and provides a local chat endpoint. No GPU or PyTorch is required for generation.

## Checkpoint support

| Input | Tested | How it runs |
|---|---|---|
| [GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | Q4_K_M with Q4_K, Q5_0, Q6_K, Q8_0 and F32 tensors | Reads named tensors and reverses the GGUF rotary layout for Q and K |
| [MLX](https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-8bit) | Single-file 8-bit affine, group size 64 | Unpacks uint32 weights with per-group scales and biases. 4-bit affine has synthetic unpack tests only |
| [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | BF16 Safetensors | Reads a single model.safetensors with config.json |
| EmberRun | Q8 and experimental Q4 | C decoder reads the packed file directly |

Only the 135M SmolLM2 architecture with tied embeddings and its original tokenizer is supported. No arbitrary GGUF architectures, sharded checkpoints, adapters, MLX Metal execution or MoE support yet. Use trusted files.

Pass a GGUF file or an MLX directory to `--model`. The first load converts in row chunks to a content-addressed file in `weights/cache`. Later launches hash the input again and reuse the conversion. Imports use Q8 by default even for lower-bit sources. Repacking can increase disk space and cannot recover lost precision. Allow 130 MiB per Q8 cache entry or 81 MiB per Q4 entry. The runtime memory setting does not limit conversion, tokenizer or filesystem cache memory.

## Quick start

Use Python 3.12 and a little-endian CPU. From the checkout on macOS or Linux, build the decoder and fetch the shared tokenizer.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cc -std=c11 -O3 -ffast-math ember.c -lm -o ember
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
zig cc -target x86_64-windows-gnu -march=x86_64_v3 -O3 -ffast-math ember.c -o ember.exe
.\EmberRun.cmd --model weights/test.gguf --resident 32
.\EmberRun.cmd --model weights/mlx --resident 130
```

## Local chat

Run `python server.py --model weights/test.gguf --resident 130` or substitute the MLX directory. Without a source the server lists available default packs created by pack.py. The OpenAI-style subset supports GET /v1/models and POST /v1/chat/completions, text only, greedy generation, one request at a time. The limit is 512 generated tokens and 4096 total tokens per request. Each request starts a fresh decoder. The unauthenticated server binds to loopback, rejects browser Origin headers and disables request logging. Keep it local. Stop with Ctrl+C.

```sh
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m-q8","messages":[{"role":"user","content":"Explain gravity."}],"max_tokens":48}'
```

## Results

Median of three launches per budget using the original BF16 source packed to Q8. The prompt asks for the capital of France, with 16 input and 24 output tokens. TTFT includes decoder startup and prompt processing. Decode measures 23 tokens after the first. Neither measure includes Python startup, checkpoint import or tokenization. The OS may cache the full file. These are short, warm runs.

| Weight budget | Windows TTFT | Windows decode | Apple M4 Max decode |
|---|---:|---:|---:|
| Stream all | 0.505 s | 25.06 tok/s | 66.16 tok/s |
| 32 MiB | 0.488 s | 31.50 tok/s | 104.82 tok/s |
| 130 MiB | 0.158 s | 106.03 tok/s | 419.66 tok/s |

**Use Q8 when possible.** Q4 reduces packed weight size from 129.2 to 80.3 MiB. In the Mac test with a 32 MiB budget it reduced logical reads from 3.98 to 1.98 GB and decoded at 60.53 tok/s. Unpacking costs CPU time. Windows Q4 stopped at eight tokens, so its timing is excluded from the comparison.

Across four prompts, Q8 matched the FP32 reference top token at 94/96 positions, Q4 at 50/96. Each comparison conditions the reference on that variant's generated prefix. This small check measures token agreement, not factual accuracy. Different CPUs can produce different text.

## Design and tests

[Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) inspired bounded staging. [PolyStrata](https://github.com/simplexai-labs/PolyStrata) inspired keeping frequently accessed weights in the faster tier. EmberRun uses a fixed resident prefix to keep the tied embedding and early layers in memory while the remaining dense matrices stream through a 394,240-byte tile.

Q8 uses one FP32 scale per row. Q4 packs groups of 32 signed values into 16 bytes plus one FP32 scale. Both use dynamic INT8 matrix inputs, integer dot products, FP32 accumulation across scales and per-head INT8 KV blocks. KV memory grows by 12,240 bytes per position up to 8192 positions. The C decoder takes token IDs via stdin.

After preparing all sources above, run `shasum -a 256 -c IMPORTS.sha256` and `python -m unittest -v`. Tests cover memory-budget parity, input rejection, MLX unpacking, atomic conversion, real imports and HTTP requests. The real import test skips if either fixture is absent. Optional FP32 checks use torch 2.15.0 and transformers 4.57.6 with `python verify.py q8` or `python verify.py q4`. Model files are excluded from the repository.
