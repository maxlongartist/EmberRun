# EmberRun

A single-threaded C11 decoder for [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct). Run a local language model without reserving GPU memory. Python handles the tokenizer, conversion and measurement. The C executable handles every forward pass and greedy sampling.

## Run

On the configured Windows PC, from the project directory in PowerShell

```powershell
.\EmberRun.cmd "Explain gravity in one sentence." --resident 130 --tokens 48
.\EmberRun.cmd --bench --tokens 24
```

On macOS or Linux from a clean checkout with Python 3.12 and a C compiler

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 tokenizers==0.22.2
mkdir -p weights
for f in config.json tokenizer.json model.safetensors; do
  curl -fLsS "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/$f" -o "weights/$f" || exit 1
done
shasum -a 256 -c SHA256SUMS || exit 1
python pack.py
cc -std=c11 -O3 -ffast-math -march=native ember.c -lm -o ember
python test.py
python run.py --bench --tokens 24
```

For Apple Silicon use `-mcpu=native` in place of `-march=native`. Windows cross-build used `zig cc -target x86_64-windows-gnu -march=x86_64_v3 -O3 -ffast-math ember.c -o ember.exe`. Use an x86-64-v3 compatible CPU for that binary. The Windows launcher expects a Python environment named env with tokenizers installed. Copy the packed model and tokenizer into weights. Only load trusted model files.

## Measurements

16 input tokens asking for the capital of France, 24 generated tokens. Median of three launches per setting, in ascending order. Time to first token includes executable startup and prefill but excludes Python startup and tokenization. Decode measures the remaining 23 tokens via stdout. Peak decoder working set measured separately using Windows PeakWorkingSet64 sampled every 10 ms or macOS time -l.

| Weight budget MiB | Windows TTFT s | Windows tok/s | Windows peak MiB | M4 Max tok/s | Mac peak MiB |
|---:|---:|---:|---:|---:|---:|
|0|0.670|19.55|4.8|96.13|2.8|
|32|0.659|22.71|36.8|115.95|34.9|
|130|0.204|88.30|133.6|440.45|131.7|

Use 130 when possible. The file is 135,439,112 bytes. Zero streams every matrix through a 394,240-byte tile. At 32 MiB, the tied embedding and first layers remain resident. The rest requires about 3.98 GB of logical reads for this prompt and answer combined. The OS may cache the whole file. Measurements exclude that cache and the Python frontend. Cold storage or real RAM pressure could slow streaming substantially.

## Design and validation

[Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse/tree/957ba270805487823396c59ea4e09339bb4680b5) inspired the bounded staging pool. [PolyStrata](https://github.com/simplexai-labs/PolyStrata/tree/88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d) inspired placing frequently reused weights in the faster tier. This original implementation applies those ideas to CPU memory and file reads. A dense model touches every layer, so a fixed prefix avoids sequential eviction churn. Every output row has an FP32 scale and signed int8 weights. Activations use dynamic int8 quantization for integer dot products. Grouped-query attention uses split-half RoPE and per-head int8 keys and values with FP32 scales. KV allocation is 12,240 bytes per position, up to 8192 positions including the prompt and all but the final prediction.

Memory settings yielded identical IDs within each tested build. Both builds answered Paris but wording diverged after that. Quantization and fast math make cross-platform parity uncertain. Optional `python verify.py` with torch 2.15.0 and transformers 4.57.6 on Mac found 94/96 teacher-forced top-1 matches against the source checkpoint evaluated in FP32 over four short prompts. This is a smoke test, not a quality benchmark.

## Next experiment

Only this fixed dense architecture is supported. No Qwen4, GGUF, CUDA, expert routing or server yet. Next measure a real MoE routing trace, then compare a frequency-based cache against LRU at equal byte budgets. Check routed IDs and logits before measuring end-to-end speed. Keep the existing server independent.
