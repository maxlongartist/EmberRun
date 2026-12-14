# Experimental Q8 GPU projection

The CPU still runs the transformer, attention and final token selection. Only the 49,152 vocabulary dot products move to the GPU. The process copies about 27.2 MiB of tied Q8 weights once at startup, then sends 576 signed bytes and reads 49,152 integer sums for each output token. Driver and context overhead is additional. Each request starts a new process. CPU mode remains the default.

| One CPU thread, 130 MiB resident | CPU tok/s | GPU head tok/s | CPU first token | GPU first token |
|---|---:|---:|---:|---:|
| Ryzen 7 7840HS + RTX 4060 Laptop, CUDA | 212.70 | 275.24 | 99.3 ms | 167.8 ms |
| M4 Max, Metal | 385.90 | 337.89 | 45.5 ms | 88.1 ms |

Median of three launches for “Explain gravity in one sentence.” on the original SmolLM2-135M-Instruct Q8 pack. Windows emitted 24 tokens and macOS emitted 26. The configurations agreed within each system. The GPU added startup latency on both machines. The CUDA run improved steady decode while Metal slowed it down. These short tests do not establish a general GPU advantage. Compare against the four-thread CPU path before enabling this option.

## Build alongside the CPU binary

Apple Silicon with Command Line Tools

```sh
cc -O3 -mcpu=native -ffp-contract=off -DEMBER_GPU -fobjc-arc ember.c metal.m -framework Metal -framework Foundation -o ember-gpu
```

Windows with CUDA 13, Visual Studio 2022 Build Tools and Zig. The included CUDA build targets SM 8.9 and the host binary requires x86-64-v3. Keep the compiled DLL beside the executable.

```powershell
.\build_cuda.cmd
zig cc -target x86_64-windows-gnu -march=x86_64_v3 -O3 -ffp-contract=off -DEMBER_GPU ember.c -o ember-gpu.exe
```

Run `python bench_gpu.py` to verify each GPU row sum against the CPU and check output IDs before timing with verification disabled. Use `python run.py --gpu-head --resident 130` or `python server.py --gpu-head --resident 130`. The minimum CPU weight budget is 28 MiB. Q4 is CPU-only.
