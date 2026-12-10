# Inkling-2-Mini · exact configuration — throughput on RTX PRO 6000 Blackwell Server Edition

[Evidence index](README.md) · **[Correctness](correctness.txt)** · [Manifests and samples](manifests.md) · [16K reading manifest](manifest.json)

Median of the 17 per-workload throughput changes vs dev: **+432.54% reading · +65.24% generation**. This compares the whole exact stack with dev, not the contribution of the port or the request masks alone.

A = dev `3806eb15f0a1731064dcd08ed6d98bad053ace5b`. B = `5de5e9d6176b46bdf414982774c83da75725f555`, the exact stack through #3314, the projection fallback and the Server Edition request policy. Neither arm contains #3315. The GPU measurements predate integration with the later `dev` for review; see [revision mapping](README.md).

| Workload | Read A → B (tok/s) | Change | Generate A → B (tok/s) | Change |
|---|---:|---:|---:|---:|
| 64 cold | 316.09 → 2,562.35 | +710.63% | 58.50 → 100.73 | +72.19% |
| 512 in sequence | 2,948.29 → 9,855.79 | +234.29% | 57.52 → 97.45 | +69.42% |
| 64 final | 1,020.96 → 2,611.46 | +155.79% | 58.70 → 100.77 | +71.69% |
| 512 cold | 1,608.11 → 9,691.55 | +502.67% | 57.49 → 97.63 | +69.83% |
| 2,048 | 2,442.50 → 14,054.29 | +475.41% | 55.74 → 92.58 | +66.07% |
| 4,096 | 2,634.45 → 13,804.82 | +424.01% | 55.10 → 91.05 | +65.24% |
| 8,192 | 2,550.14 → 13,286.33 | +421.00% | 54.37 → 88.86 | +63.44% |
| 16,384 | 2,220.23 → 12,041.14 | +442.34% | 51.86 → 82.83 | +59.72% |
| 32,768 | 1,709.42 → 9,991.22 | +484.48% | 46.94 → 72.42 | +54.29% |
| Chat 1 | 2,059.96 → 13,111.96 | +536.52% | 57.69 → 97.75 | +69.45% |
| Chat 2 | 2,322.01 → 13,417.55 | +477.84% | 55.56 → 92.94 | +67.30% |
| Chat 3 | 2,561.26 → 13,639.67 | +432.54% | 55.68 → 92.25 | +65.69% |
| Chat 4 | 2,515.00 → 13,384.42 | +432.18% | 55.13 → 90.95 | +64.96% |
| Chat 5 | 2,436.49 → 12,910.09 | +429.86% | 54.71 → 89.78 | +64.09% |
| Chat 6 | 2,402.03 → 12,743.15 | +430.52% | 53.72 → 88.53 | +64.79% |
| Chat 7 | 2,421.84 → 12,933.06 | +434.02% | 54.02 → 87.38 | +61.74% |
| Chat 8 | 2,376.31 → 12,635.09 | +431.71% | 53.96 → 87.20 | +61.60% |

No workload had a negative change against dev: **0/17 in prefill and 0/17 in decode**. This does not measure what the request policy gains over an all-on corrected build.

### How to read the numbers

Measured on 9 December 2026 on one NVIDIA RTX PRO 6000 Blackwell Server Edition (SM 12.0, 97,887 MiB, driver 580.196.07). AMD EPYC 9B45; g4-standard-48, 48 vCPUs, 180 GiB provisioned RAM; eight OpenMP threads bound close to cores. Local snapshot on a 150 GB Hyperdisk Balanced volume. Ubuntu 24.04 x86-64, GCC 13.3.0, CUDA 12.8.93.

Model: `unsloth/Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1 / Inkling-2-Mini-UD-Q4_K_XL.gguf`, SHA-256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`. Text-only; no vision tower or MTP. One slot; prompt prefix reuse and the prefix store were off. Chat rows are eight separate fixed chat payloads, **not** a multi-turn KV reuse test. The first three rows run in order in one process. The remaining 14 run in separate processes, including the independent cold 512.

For each of 15 groups: warm up A then B (not counted); then `A B B A | B A A B`, each letter the whole group with fresh session state. Seven 30-second pauses between retained runs, outside the clock. Reading is the prompt token count divided by client submit-to-first-DATA time; generation is `(output tokens − 1) / (last DATA − first DATA)`. Each cell uses four measurements per arm; change = `100 × (median B / median A − 1)`. The headline is a median across workloads, not a pooled speedup. All 17 rows are shown. No group crossed the 10% spread trigger or failed the GPU telemetry check.

The same private observer ran in A and B. Copying logits into RAM before sampling **is** included in both timings; writing the buffers and comparing them is not. These are not observer-free production numbers. The sample files include counts and client timestamps for the first, second and last output, enough to reconstruct throughput, TTFT and the first decode interval. No prompt payloads, generated prose, weights, host credentials or raw FP32 vectors are published.
