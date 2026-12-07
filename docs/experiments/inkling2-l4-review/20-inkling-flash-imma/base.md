# Inkling-2 Mini · Flash + IMMA — throughput on NVIDIA L4

[Evidence index](../README.md) · **[Correctness](correctness.txt)** · [All manifests and samples](manifests.md) · [16K reading manifest](manifest.json)

Median of the 17 per-workload throughput changes vs dev: **+388.73% reading · +83.31% generation**. On the same build, enabling Flash and IMMA together gave **+33.38%** median reading throughput; generation ranged from -0.92% to +1.00%. Neither feature was isolated.

A = dev; B = full branch with Flash and IMMA off; C = the same branch with both on. A → C is the overall result with reduced precision; B → C isolates the pair, not either option.

Reference: `c8c281865b6c3cacb289fa470755c3083d45e8db`. Measured full branch: `75024ed15352743c44a160425e8da58286871ec0`. These are historical binaries; **the review stack at `3332e66a` on `dev` `34321d36` was not re-benchmarked**. The report is linked from the relevant PR; it is not an incremental PR benchmark.

| Workload | Read A → B → C (tok/s) | C vs A | C vs B | Generate A → B → C (tok/s) | C vs A | C vs B |
|---|---:|---:|---:|---:|---:|---:|
| 64 cold | 99.75 → 691.27 → 694.37 | +596.10% | +0.45% | 28.99 → 52.49 → 52.43 | +80.88% | -0.11% |
| 512 in sequence | 902.59 → 2,301.43 → 2,493.16 | +176.22% | +8.33% | 28.57 → 50.98 → 51.25 | +79.38% | +0.52% |
| 64 final | 295.99 → 681.32 → 681.19 | +130.14% | -0.02% | 29.10 → 52.18 → 52.37 | +79.95% | +0.36% |
| 512 cold | 508.71 → 2,413.05 → 2,643.05 | +419.56% | +9.53% | 28.58 → 51.28 → 51.35 | +79.67% | +0.13% |
| 2,048 | 702.51 → 2,661.62 → 3,308.07 | +370.90% | +24.29% | 27.58 → 49.74 → 49.80 | +80.58% | +0.11% |
| 4,096 | 747.65 → 2,585.21 → 3,416.60 | +356.98% | +32.16% | 26.84 → 48.86 → 49.19 | +83.31% | +0.69% |
| 8,192 | 721.27 → 2,434.65 → 3,439.67 | +376.89% | +41.28% | 25.77 → 47.83 → 47.85 | +85.67% | +0.04% |
| 16,384 | 619.23 → 2,205.67 → 3,415.85 | +451.63% | +54.87% | 23.92 → 45.22 → 45.40 | +89.82% | +0.41% |
| 32,768 | 473.20 → 1,834.87 → 3,224.24 | +581.37% | +75.72% | 20.74 → 40.98 → 40.69 | +96.22% | -0.71% |
| Chat 1 | 637.02 → 2,600.01 → 2,957.84 | +364.32% | +13.76% | 28.28 → 50.36 → 50.31 | +77.90% | -0.10% |
| Chat 2 | 670.52 → 2,610.28 → 3,277.04 | +388.73% | +25.54% | 27.27 → 49.42 → 49.36 | +81.02% | -0.13% |
| Chat 3 | 731.58 → 2,530.36 → 3,375.10 | +361.35% | +33.38% | 26.72 → 48.52 → 48.62 | +81.99% | +0.21% |
| Chat 4 | 714.55 → 2,467.50 → 3,390.83 | +374.54% | +37.42% | 25.97 → 47.90 → 48.11 | +85.25% | +0.44% |
| Chat 5 | 695.13 → 2,420.26 → 3,409.06 | +390.42% | +40.86% | 25.59 → 47.61 → 47.65 | +86.22% | +0.09% |
| Chat 6 | 685.93 → 2,386.18 → 3,402.96 | +396.11% | +42.61% | 25.01 → 46.75 → 46.32 | +85.19% | -0.92% |
| Chat 7 | 686.83 → 2,381.79 → 3,407.82 | +396.17% | +43.08% | 25.30 → 46.96 → 46.97 | +85.67% | +0.01% |
| Chat 8 | 673.01 → 2,354.22 → 3,399.67 | +405.14% | +44.41% | 25.07 → 46.82 → 47.29 | +88.62% | +1.00% |

### How to read the numbers

One physical NVIDIA L4 (SM 8.9, 23,034 MiB; driver 580.82.07), CUDA 13.0.88, GCC 13.3.0, Intel Xeon CPU @ 2.20 GHz, 12 logical CPUs, 55,530,568 kB host RAM, overlay filesystem. Model: `Inkling-2-Mini-UD-Q4_K_XL.gguf:e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`.

For each group: one discarded warm-up per arm, then `ABCCBA then BCAACB`; four retained measurements per workload and arm. The first three rows share a process in order; the other workload groups start separately. Reading is prompt tokens divided by time to first emitted token; generation counts tokens after the first over the interval from the first emission to the last emission. Each cell is a median of four observations. Change = 100 × (trial median / reference median − 1). The headline is the median across 17 workloads, not a pooled speedup. Negative results are included. See the manifests for build and launch commands and the public sample files for token counts and first/last timestamps. Prompt payloads, generated prose, weights and raw FP32 vectors are not published.
