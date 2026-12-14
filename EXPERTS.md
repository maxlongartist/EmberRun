# Qwen4 expert cache experiment

For end-to-end generation and the native kernel benchmark, see [Qwen4 short completions](QWEN.md). This page describes the earlier cache probe.

Run `python experts.py /path/to/trunk.gguf --layer 0 --mib 16` with a trusted qwen4exp GGUF containing packed expert tensors and an FP32 router. This probe is separate from the SmolLM2 text decoder.

The script reads the checkpoint layout and computes raw router scores for a seeded synthetic 2,048-element input. It selects the eight highest scores in the tested model, evaluates the separate gated feed-forward experts and compares their output arrays against uncached evaluation. The cache evicts least recently used entries by packed byte size. It bypasses entries larger than its budget. Temporary dequantization buffers, file mappings and Python overhead are outside the limit.

## Measured on a 35B-A3B checkpoint

- 40 layers with 256 routed experts each. The packed expert tensors occupied 12,108,955,648 bytes.
- Reading eight experts per layer would touch 378,404,864 bytes per token before cache reuse. That excludes attention, shared experts and all other weights.
- Layer zero used IQ2_XXS gate and up weights and IQ3_S down weights. Eight packed entries occupied 7,929,856 bytes.
- Repeating the same synthetic input yielded eight cold misses followed by eight hits. Cached and uncached output arrays were identical.

The repeated input tests reuse and numerical fidelity. It cannot predict the hit rate on natural prompts. The experiment does not implement full routing semantics, shared expert combination, attention, recurrent state, speculative decoding or Qwen4 text generation.
