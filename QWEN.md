# Experimental Qwen4 short completions

EmberRun can finish a sentence on CPU with the SC117 35B-A3B IQ3_XXS checkpoint. This is a research decoder for checking individual layers and measuring bottlenecks. Output quality varies. For example, a prompt about France produced “ Paris. The capital of” while the equivalent Japan prompt returned a blank to fill in. Independent token and logit parity remains unverified.

## What you need

- A trusted, prepared `qwen4exp` trunk GGUF with 40 layers, 256 routed experts per layer and eight active experts. The tested layout uses the Strata trunk and the matching original second GGUF shard containing `per_layer_token_embd.weight`.
- The matching tokenizer directory containing `vocab.json` and `merges.txt`. EmberRun uses byte-level BPE with a vocabulary sanity check. Special tokens and chat formatting are unverified.
- Substantial free host memory. Allow roughly 10 GiB for expanded dense and shared weights alone, plus mapped pages, recurrent state and temporary buffers. A zero expert cache still uses the OS page cache. The SmolLM2 resident budget does not apply.

Install the Python dependencies with `python -m pip install -r requirements.txt`. Build the native library from the project root using a compiler with C11 and `_Float16` support. Choose one command for your target.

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

The decoder combines per-layer embeddings, hyper-connections, recurrent delta layers, short dense attention, routed experts and a shared expert. It evaluates at most 128 positions and predicts one final token. Prompt plus requested output must fit in 129 tokens, with 1–64 output tokens via HTTP. Only greedy raw completions are supported. Long-context sparse attention, streaming, chat and GPU offload remain future work.

## Measurements

Two consecutive dashboard API calls on a Ryzen 7 7840HS running Windows, four workers, no explicit expert cache, five input tokens and five generated tokens each.

| Request | First token | Subsequent decode |
|---|---:|---:|
| First after server startup | 33.31 s | 1.42 tokens/s |
| Repeated prompt | 3.17 s | 1.34 tokens/s |

First-token timing starts after tokenization and includes lazy weight expansion. OS file caches were uncontrolled. Each decode rate covers just four tokens. These are smoke tests.

To isolate the expert sublayer run `python moe.py trunk.gguf --threads 4 --mib 16 --repeat 5` with one BLAS thread. The native kernel reads packed IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S blocks using [gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) codebooks. On a repeated synthetic vector the warmed layer-zero median was 6.878 ms with packed parallel products and 531.763 ms with serial dequantization and NumPy products. This comparison includes parallelism and avoids repeatedly materializing routed weights. It applies only to the expert sublayer.

All 40 expert sublayers produced finite values. Layers 0, 1, 2, 3 and 8 covered all six formats, selected identical experts and had relative L2 output errors below 4.4e-7 against the Python reference. Both paths share routing and shared-expert logic.
