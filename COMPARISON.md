# Qwen4 comparison on a laptop

**Result.** EmberRun generated text on CPU using the same two Heretic IQ3_XXS GGUF shards (BF16 per-layer embeddings) used by the running PolyStrata configuration. PolyStrata generated much faster with GPU acceleration and speculative decoding. The engines did not agree on every output.

The PC had a Ryzen 7 7840HS and an RTX 4060 Laptop GPU. Requests ran sequentially with temperature zero, thinking off, no streaming and a six-token output limit. Both servers reported the same token counts. The servers used their own tokenizers. Exact input IDs on the PolyStrata side were unavailable. No user prompts or model files are needed to inspect the results.

| User message | Input tokens | EmberRun first token | EmberRun decode tok/s | PolyStrata prompt ms | PolyStrata reported tok/s |
|---|---:|---:|---:|---:|---:|
| What is the capital of France? | 30 | 17.38 s | 1.66 | 214.1 | 85.7 |
| What is the capital of Japan? | 30 | 16.23 s | 1.70 | 169.3 | 109.7 |
| Count from one to twenty in English. | 31 | 16.86 s | 1.69 | 168.5 | 117.4 |

EmberRun used four CPU workers, a zero MiB explicit expert cache and no prefix reuse for the table. The CPU timer covers five decode intervals after the first token. PolyStrata reported six tokens per generation timer, zero prompt-cache hits, and four, four and three accepted draft tokens respectively. Its prompt timing excludes server queueing and transport. For example, the first PolyStrata request took 35.6 seconds over the test connection despite the short internal timer. These samples describe two deployment configurations. They cannot establish an engine-only speed ratio, sustained throughput or latency under load.

At six tokens the Japan completions matched, while the France responses differed in Markdown formatting. The counting responses began with different list formats. At a twelve-token limit both systems produced the correct capitals. This is a regression probe, with no general accuracy conclusion.

## Fixed-prefix follow-up

With template reuse enabled in the CLI, time to first token was 17.23 s on the first message, 7.63 s on the second and 8.78 s on the third. The first 16 tokens were identical across messages. All 18 generated IDs matched the first six IDs of each uncached EmberRun twelve-token probe. This is one pass. It measures a common instruction prefix and says little about workloads with different templates.

## Reproduce

These measurements predate [four-token batching](QWEN_BATCH.md). Pass `--batch 1` for the earlier single-token configuration.

Use [the Qwen4 build instructions](QWEN.md) with the original first and second GGUF shards. Query each server's model list and substitute its model ID. Use the server's configured authentication where required. Keep authentication out of saved transcripts.

```json
{
  "model": "qwen4-merged-iq3",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0,
  "reasoning_effort": "off",
  "stream": false,
  "max_tokens": 6
}
```

POST each message to `/v1/chat/completions`. Read EmberRun's `/stats` history and PolyStrata's response timings. To measure EmberRun without template reuse, start a new process per prompt. To check reuse, issue the three messages on one server. The equivalent local test is

```sh
python qwen.py first.gguf second.gguf tokenizer_dir --tokens 6 --show-ids \
  --message "What is the capital of France?" \
  --message "What is the capital of Japan?" \
  --message "Count from one to twenty in English."
```
