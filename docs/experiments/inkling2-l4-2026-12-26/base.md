# Inkling-2 Mini · throughput on NVIDIA L4

[Evidence index](README.md) · **[Correctness](correctness.txt)** · [All manifests and samples](manifests.md) · [16K reading manifest](manifest.json)

Median of the 17 per-workload throughput changes against dev on December 26, 2026, **+143.17% reading · +4.53% generation**. Both rates improved on all 17 workloads.

A is dev `cb5af03cc1748eef1f66e783d3ea0bb8d10f97e1`. B is the cumulative rebase `5245d3f9ee5d7c89f29c1121cce9d52ea2d1bb3a` through #3314. These are the commits built for the L4 comparison. Neither Flash/IMMA nor the separate RTX PRO 6000 port is part of this run. See [review checks](review-checks.md) for subsequent integration.

| Workload | Read A → B (tok/s) | Change | Generate A → B (tok/s) | Change |
|---|---:|---:|---:|---:|
| 64 cold | 30.63 → 689.55 | +2151.20% | 48.85 → 51.28 | +4.99% |
| 512 in sequence | 1,166.09 → 2,373.48 | +103.54% | 48.65 → 50.86 | +4.53% |
| 64 final | 315.86 → 682.38 | +116.04% | 49.12 → 51.55 | +4.95% |
| 512 cold | 223.37 → 2,534.17 | +1034.51% | 48.77 → 51.03 | +4.63% |
| 2,048 | 524.29 → 3,052.24 | +482.16% | 48.12 → 50.17 | +4.27% |
| 4,096 | 856.14 → 2,963.18 | +246.11% | 47.74 → 49.96 | +4.65% |
| 8,192 | 1,189.43 → 2,892.36 | +143.17% | 47.13 → 49.20 | +4.41% |
| 16,384 | 1,460.19 → 2,765.37 | +89.39% | 45.52 → 47.44 | +4.20% |
| 32,768 | 1,392.34 → 2,408.43 | +72.98% | 42.96 → 44.66 | +3.95% |
| Chat 1 | 350.03 → 2,679.10 | +665.40% | 48.25 → 50.42 | +4.49% |
| Chat 2 | 526.54 → 2,768.71 | +425.83% | 47.87 → 49.80 | +4.02% |
| Chat 3 | 921.36 → 2,894.53 | +214.16% | 47.66 → 49.82 | +4.53% |
| Chat 4 | 1,069.20 → 2,838.28 | +165.46% | 47.10 → 49.24 | +4.55% |
| Chat 5 | 1,144.20 → 2,701.66 | +136.12% | 46.86 → 49.16 | +4.90% |
| Chat 6 | 1,231.16 → 2,844.37 | +131.03% | 46.28 → 48.28 | +4.32% |
| Chat 7 | 1,261.93 → 2,852.68 | +126.06% | 46.83 → 49.02 | +4.66% |
| Chat 8 | 1,263.06 → 2,769.84 | +119.30% | 46.76 → 48.95 | +4.68% |

### How to read the numbers

Cold means the first request after READY. The branch prepares the CUDA chain before READY and dev does so on its first request. For 64 cold, the median of startup plus time to first token was **17.021 s on A and 12.268 s on B**. Startup is included only in this separate measure.

One warm-up per build was discarded before four timed pairs. Groups alternated between AB BA BA AB and BA AB AB BA, so each build went first twice. The first three requests shared one process per build in the listed order. Every other workload started its own process. Timed runs used greedy sampling at temperature zero, one slot, no MTP and no prefix reuse. The chunk size was 1,024 rows at 32K and 2,048 rows elsewhere.

Reading counts prompt tokens divided by time to the first token. Generation counts tokens after the first divided by time from first to last token. The change is 100 × (median B / median A − 1) using the four retained samples per build. The headline reports the median of those changes across the 17 workloads.

### Hardware and build

One physical NVIDIA L4, SM 8.9, 23,034 MiB VRAM, 72 W, driver 580.82.07. CUDA 13.0.88, GCC 13.3.0, Linux 6.6.159+ x86-64, Intel Xeon CPU at 2.20 GHz, 12 logical CPUs, 55,530,568 kB host RAM and ephemeral overlay storage. The physical storage device was unavailable to the guest.

Both builds used `Inkling-2-Mini-UD-Q4_K_XL.gguf`, SHA-256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`. Both ran `make -C c -j3 CUDA=1 CUDA_ARCH=sm_89 inkling` in clean source trees. The [manifests](manifests.md) record the build and benchmark commands, server settings and binary hashes. The probes for full logits used the same CUDA objects as the timed binaries.
