"""Optional full precision, teacher-forced top-1 comparison."""

import sys

import torch
from transformers import AutoModelForCausalLM

from run import encode, generate, root

torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained(
    root / "weights", local_files_only=True, dtype=torch.float32
)

quant = sys.argv[1] if len(sys.argv) > 1 else "q8"
hits = total = 0
for prompt in [
    "What is the capital of France?",
    "Write a short poem about clouds.",
    "What is 5 plus 7?",
    "Explain gravity in one sentence.",
]:
    ids = encode(prompt)
    out = generate(ids, 130, 24, quant)[0]
    with torch.no_grad():
        pred = (
            model(torch.tensor([ids + out[:-1]]))
            .logits[0, len(ids) - 1 :]
            .argmax(-1)
            .tolist()
        )
    hits += sum(x == y for x, y in zip(pred, out))
    total += len(out)
    print(prompt, hits, total)
print(f"Top-1 agreement {hits}/{total}")
