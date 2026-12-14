import argparse
import os
import subprocess
import statistics
import time
from pathlib import Path
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
tok = Tokenizer.from_file(str(root/'weights/tokenizer.json'))
exe = root/('ember.exe' if os.name == 'nt' else 'ember')

def encode(prompt):
    return tok.encode(f'<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n').ids

def generate(ids, budget, count):
    start = time.perf_counter()
    cmd = [str(exe), str(root/'weights/model.q8'), str(budget), str(count), *map(str, ids)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        result = []
        stamps = []
        for token in proc.stdout:
            stamps.append(time.perf_counter())
            result.append(int(token))
        if proc.wait() or not result:
            raise RuntimeError('decoder failed')
    return result, stamps[0]-start, (len(result)-1)/(stamps[-1]-stamps[0]) if len(result)>1 else 0

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('prompt', nargs='?', default='What is the capital of France?')
    p.add_argument('--resident', type=int, default=32)
    p.add_argument('--tokens', type=int, default=48)
    p.add_argument('--bench', action='store_true')
    a = p.parse_args()
    ids = encode(a.prompt)
    baseline = None
    for budget in ([0,32,130] if a.bench else [a.resident]):
        runs = [generate(ids,budget,a.tokens) for _ in range(3 if a.bench else 1)]
        if baseline is None:
            baseline = runs[0][0]
            print(tok.decode(baseline))
        if any(r[0]!=baseline for r in runs):
            raise RuntimeError('token mismatch')
        print(f'{budget} MiB, {len(ids)} in, {len(baseline)} out, '
              f'TTFT {statistics.median(r[1] for r in runs):.3f}s, '
              f'decode {statistics.median(r[2] for r in runs):.2f} tok/s')
