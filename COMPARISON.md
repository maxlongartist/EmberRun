# Qwen4 comparison on a laptop

**EmberRun is still slower than PolyStrata.** The release target is to match it on both generation speed and end-to-end throughput on the same hardware, with output checks. These observations do not establish parity.

## Paired CUDA mixers

The Ryzen 7 7840HS and RTX 4060 Laptop ran each server separately with the Heretic IQ3_XXS GGUF and BF16 per-layer embeddings. A client sent the [same three prompts](bench_chat.py) over a local network SSH tunnel with thinking disabled, temperature zero and 128 output tokens. EmberRun used four workers and `--gpu-dense 2048 --gpu-cache 4096 --mtp 1`. PolyStrata used its deployed speculative settings. Both PolyStrata passes followed service restarts, one before the successful EmberRun run and the other after. An earlier EmberRun connection attempt failed a port check before sending any prompts.

| Server | B-tree | Linked lists | Story | Median after first text | Median overall |
|---|---:|---:|---:|---:|---:|
| PolyStrata before EmberRun | 78.74 | 94.26 | 67.25 | 78.74 | 51.13 |
| EmberRun paired | 11.81 | 13.33 | 11.46 | 11.81 | 9.93 |
| PolyStrata after EmberRun | 79.37 | 93.87 | 67.10 | 79.37 | 52.68 |

The prompt columns estimate tokens/s as 127 divided by seconds between first and last visible text. Grouped events and network buffering can inflate that estimate. Overall throughput uses all 128 tokens and elapsed time through stream completion. PolyStrata delivered 5.15–5.31 times EmberRun’s median overall throughput in this test.

| Server | B-tree first / total s | Linked lists first / total s | Story first / total s |
|---|---:|---:|---:|
| PolyStrata before EmberRun | 0.913 / 2.526 | 0.647 / 1.995 | 0.604 / 2.504 |
| EmberRun paired | 5.579 / 16.342 | 1.659 / 11.259 | 1.794 / 12.887 |
| PolyStrata after EmberRun | 0.870 / 2.471 | 0.567 / 1.933 | 0.532 / 2.430 |

EmberRun reported 50/47/46 input tokens and 73/67/85 content events. PolyStrata reported 49/47/45 input tokens and 125/113/126 then 120/113/126 events. EmberRun’s three token hashes matched the [separate and paired local builds](QWEN_BATCH.md#direct-comparison). This does not establish matching text or quality across engines. These prompts have been used for tuning. Cache state, temperatures and clock speeds were uncontrolled.

## Earlier CUDA mixer comparison

Both servers ran separately on the same Ryzen 7 7840HS and RTX 4060 Laptop with the Heretic IQ3_XXS GGUF and BF16 per-layer embeddings. The same client sent [three single-turn prompts](bench_chat.py) in order through a local network SSH tunnel with temperature zero and thinking off. Each response reached 128 tokens. PolyStrata used its deployed speculative settings. EmberRun used four workers, `--gpu-dense 2048 --gpu-cache 4096 --mtp 1`. PolyStrata served the first pass before the EmberRun test and the second after its service restarted.

| Server | B-tree | Linked lists | Story | Median after first text | Median overall |
|---|---:|---:|---:|---:|---:|
| PolyStrata before restart | 57.83 | 68.23 | 49.20 | 57.83 | 36.19 |
| EmberRun with CUDA mixers | 8.71 | 9.73 | 8.07 | 8.71 | 7.00 |
| PolyStrata after restart | 85.28 | 101.41 | 69.18 | 85.28 | 19.23 |

Rates are tokens per second. Each prompt column estimates throughput after first visible text as 127 divided by the interval from first to last text event. This can overstate decode speed when events arrive in bursts. EmberRun sent 73/67/85 events. PolyStrata sent 125/113/126 and 124/111/126. Overall throughput uses all 128 tokens and elapsed request time through stream completion.

| Server | B-tree first / total s | Linked lists first / total s | Story first / total s |
|---|---:|---:|---:|
| PolyStrata before restart | 1.434 / 3.640 | 0.845 / 2.706 | 0.955 / 3.537 |
| EmberRun with CUDA mixers | 6.510 / 21.085 | 2.284 / 15.348 | 2.538 / 18.277 |
| PolyStrata after restart | 29.741 / 31.230 | 5.397 / 6.657 | 2.123 / 3.975 |

Input token counts differed slightly (49/47/45 for PolyStrata, 50/47/46 for EmberRun). Generated text differed across engines. EmberRun matched the full generated-token SHA-256 hashes from the [previous greedy run](QWEN_BATCH.md#asynchronous-expert-results). Its internal decode rates were 8.645, 9.705 and 8.031 tokens/s. Run order, cache warmth, clock speeds and network buffering were uncontrolled. The large spread across PolyStrata runs makes a single fixed tokens/s target unreliable.

## Earlier streaming 128-token responses

Both servers ran separately on the same Ryzen 7 7840HS and RTX 4060 Laptop with the same Heretic IQ3_XXS shards and BF16 per-layer embeddings. Each served the three prompts from [bench_chat.py](bench_chat.py) in order, with thinking off and temperature zero. Each response reached 128 tokens. EmberRun used four workers, a 2,048 MiB dense budget, a 4,096 MiB expert budget and no drafting. PolyStrata used its deployed settings including speculative decoding.

| Configuration | B-tree | Linked lists | Story | Median after first text | Median overall |
|---|---:|---:|---:|---:|---:|
| PolyStrata | 24.64 | 21.02 | 37.85 | 24.64 | 15.01 |
| EmberRun fixed slots | 4.51 | 4.71 | 5.03 | 4.71 | 4.14 |
| EmberRun sized slots (provisional) | 5.24 | 5.26 | 5.29 | 5.26 | 4.47 |

Rates are tokens per second. The three prompt columns estimate generation speed as 127 divided by seconds between first and last visible text. PolyStrata emitted 125, 111 and 127 text events, so grouping can affect these estimates. Overall speed includes prompt processing and transport through a local network SSH tunnel. The prompts took 49/47/45 input tokens on PolyStrata and 50/47/46 on EmberRun. Outputs differed. This was one sequential run per configuration with uncontrolled thermal and page cache state.

| Configuration | B-tree first / total seconds | Linked lists first / total | Story first / total |
|---|---:|---:|---:|
| PolyStrata | 8.604 / 13.763 | 2.484 / 8.527 | 3.005 / 6.360 |
| EmberRun fixed slots | 9.222 / 37.382 | 3.994 / 30.944 | 3.865 / 29.100 |
| EmberRun sized slots (provisional) | 7.799 / 32.056 | 3.242 / 27.396 | 4.621 / 28.648 |

The [size-aware cache](QWEN_BATCH.md#resident-weights) held 3,632 experts versus 3,177 at the same budget (+14.3%). A second benchmark client briefly queued an extra request between the second and third responses of the sized run before cancellation. The server counted 161,280 expert jobs versus 157,440 in the fixed run. This may affect cache state and third-request latency. The table includes only the three completed responses. Repeat in isolation before attributing a speedup to the layout. Even the faster observed median is around one fifth of PolyStrata's generation rate.

To reproduce locally, start the [CUDA server](QWEN_BATCH.md#resident-weights) and run `python bench_chat.py qwen4-merged-iq3`. For another loopback endpoint, substitute its advertised model ID and pass `--port` with its port. Use `--auth` only if the trusted local endpoint requires a bearer token from the BENCH_API_KEY environment variable. Keep credentials out of source control.

## Earlier six-token CPU probe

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
