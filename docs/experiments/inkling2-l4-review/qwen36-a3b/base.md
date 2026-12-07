# Qwen3.6-35B-A3B · shared-code check — throughput on NVIDIA L4

[Evidence index](../README.md) · **[Correctness](correctness.txt)** · [All manifests and samples](manifests.md) · [16K reading manifest](manifest.json)

Median of the 17 per-workload throughput changes vs dev: **+2.14% reading · +0.08% generation**.

A = dev; B = full Inkling-series branch running Qwen. These are shared-code results, not an Inkling Flash/IMMA benchmark or a standalone Qwen preload benchmark.

Reference: `c8c281865b6c3cacb289fa470755c3083d45e8db`. Measured full branch: `75024ed15352743c44a160425e8da58286871ec0`. These are historical binaries; **the review stack at `3332e66a` on `dev` `34321d36` was not re-benchmarked**. The report is linked from the relevant PR; it is not an incremental PR benchmark.

| Workload | Read A → B (tok/s) | Change | Generate A → B (tok/s) | Change |
|---|---:|---:|---:|---:|
| 64 cold | 509.48 → 727.55 | +42.80% | 73.04 → 72.95 | -0.12% |
| 512 in sequence | 3,044.24 → 3,026.78 | -0.57% | 73.45 → 73.43 | -0.03% |
| 64 final | 1,086.77 → 1,089.22 | +0.23% | 73.00 → 72.92 | -0.11% |
| 512 cold | 2,239.25 → 2,672.73 | +19.36% | 73.11 → 73.17 | +0.09% |
| 2,048 | 3,409.94 → 3,626.05 | +6.34% | 71.90 → 72.02 | +0.16% |
| 4,096 | 3,522.47 → 3,647.84 | +3.56% | 70.94 → 71.12 | +0.25% |
| 8,192 | 3,583.83 → 3,647.55 | +1.78% | 68.78 → 68.94 | +0.23% |
| 16,384 | 3,438.06 → 3,475.93 | +1.10% | 67.33 → 67.39 | +0.08% |
| 32,768 | 3,163.28 → 3,172.22 | +0.28% | 59.36 → 59.44 | +0.13% |
| Chat 1 | 2,289.20 → 2,646.82 | +15.62% | 84.18 → 84.12 | -0.07% |
| Chat 2 | 3,267.33 → 3,489.29 | +6.79% | 81.16 → 81.35 | +0.22% |
| Chat 3 | 3,419.62 → 3,536.27 | +3.41% | 88.60 → 86.17 | -2.74% |
| Chat 4 | 3,566.60 → 3,653.20 | +2.43% | 77.68 → 77.54 | -0.18% |
| Chat 5 | 3,603.13 → 3,680.11 | +2.14% | 75.26 → 75.15 | -0.15% |
| Chat 6 | 3,604.62 → 3,669.86 | +1.81% | 71.96 → 72.11 | +0.21% |
| Chat 7 | 3,578.31 → 3,622.86 | +1.25% | 73.32 → 72.78 | -0.74% |
| Chat 8 | 3,530.89 → 3,597.55 | +1.89% | 71.86 → 71.97 | +0.15% |

### How to read the numbers

One physical NVIDIA L4 (SM 8.9, 23,034 MiB; driver 580.82.07), CUDA 13.0.88, GCC 13.3.0, Intel Xeon CPU @ 2.20 GHz, 12 logical CPUs, 55,530,568 kB host RAM, overlay filesystem. Model: `Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64@c619aa594ad1e70af82168fb6b4878427896e21c`.

For each group: one discarded warm-up per arm, then `ABBA then BAAB`; four retained measurements per workload and arm. The first three rows share a process in order; the other workload groups start separately. Reading is prompt tokens divided by time to first emitted token; generation counts tokens after the first over the interval from the first emission to the server’s completion signal. Each cell is a median of four observations. Change = 100 × (trial median / reference median − 1). The headline is the median across 17 workloads, not a pooled speedup. Negative results are included. See the manifests for build and launch commands and the public sample files for token counts and first/last timestamps. Prompt payloads, generated prose, weights and raw FP32 vectors are not published.
