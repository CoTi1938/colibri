# Inkling-2 Mini · exact configuration — throughput on NVIDIA L4

[Evidence index](../README.md) · **[Correctness](correctness.txt)** · [All manifests and samples](manifests.md) · [16K reading manifest](manifest.json)

Median of the 17 per-workload throughput changes vs dev: **+248.18% reading · +82.06% generation**.

A = dev; B = full branch, Flash and IMMA both off. Evidence for the exact part of the series, not the standalone effect of PR 19.

Reference: `c8c281865b6c3cacb289fa470755c3083d45e8db`. Measured full branch: `75024ed15352743c44a160425e8da58286871ec0`. These are historical binaries; **the review stack at `3332e66a` on `dev` `34321d36` was not re-benchmarked**. The report is linked from the relevant PR; it is not an incremental PR benchmark.

| Workload | Read A → B (tok/s) | Change | Generate A → B (tok/s) | Change |
|---|---:|---:|---:|---:|
| 64 cold | 99.75 → 691.27 | +592.99% | 28.99 → 52.49 | +81.08% |
| 512 in sequence | 902.59 → 2,301.43 | +154.98% | 28.57 → 50.98 | +78.46% |
| 64 final | 295.99 → 681.32 | +130.18% | 29.10 → 52.18 | +79.31% |
| 512 cold | 508.71 → 2,413.05 | +374.35% | 28.58 → 51.28 | +79.45% |
| 2,048 | 702.51 → 2,661.62 | +278.87% | 27.58 → 49.74 | +80.38% |
| 4,096 | 747.65 → 2,585.21 | +245.78% | 26.84 → 48.86 | +82.06% |
| 8,192 | 721.27 → 2,434.65 | +237.55% | 25.77 → 47.83 | +85.60% |
| 16,384 | 619.23 → 2,205.67 | +256.20% | 23.92 → 45.22 | +89.04% |
| 32,768 | 473.20 → 1,834.87 | +287.76% | 20.74 → 40.98 | +97.62% |
| Chat 1 | 637.02 → 2,600.01 | +308.15% | 28.28 → 50.36 | +78.08% |
| Chat 2 | 670.52 → 2,610.28 | +289.29% | 27.27 → 49.42 | +81.24% |
| Chat 3 | 731.58 → 2,530.36 | +245.88% | 26.72 → 48.52 | +81.61% |
| Chat 4 | 714.55 → 2,467.50 | +245.32% | 25.97 → 47.90 | +84.44% |
| Chat 5 | 695.13 → 2,420.26 | +248.18% | 25.59 → 47.61 | +86.05% |
| Chat 6 | 685.93 → 2,386.18 | +247.88% | 25.01 → 46.75 | +86.91% |
| Chat 7 | 686.83 → 2,381.79 | +246.78% | 25.30 → 46.96 | +85.65% |
| Chat 8 | 673.01 → 2,354.22 | +249.81% | 25.07 → 46.82 | +86.76% |

### How to read the numbers

One physical NVIDIA L4 (SM 8.9, 23,034 MiB; driver 580.82.07), CUDA 13.0.88, GCC 13.3.0, Intel Xeon CPU @ 2.20 GHz, 12 logical CPUs, 55,530,568 kB host RAM, overlay filesystem. Model: `Inkling-2-Mini-UD-Q4_K_XL.gguf:e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`.

For each group: one discarded warm-up per arm, then `ABCCBA then BCAACB`; four retained measurements per workload and arm. The first three rows share a process in order; the other workload groups start separately. Reading is prompt tokens divided by time to first emitted token; generation counts tokens after the first over the interval from the first emission to the last emission. Each cell is a median of four observations. Change = 100 × (trial median / reference median − 1). The headline is the median across 17 workloads, not a pooled speedup. Negative results are included. See the manifests for build and launch commands and the public sample files for token counts and first/last timestamps. Prompt payloads, generated prose, weights and raw FP32 vectors are not published.
