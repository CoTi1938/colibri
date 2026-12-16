# My work on Colibri

I work on [Colibri](https://github.com/JustVugg/colibri) with a lot of help from LLMs. I test how fast models run on different machines, how much memory they need and whether the changes affect their answers.

[65 pull requests in the main branch](UPSTREAM-PRS.md) · [23 under review as of 16 December 2026](https://github.com/JustVugg/colibri/pulls?q=is%3Apr+author%3ACoTi1938+is%3Aopen)

## CUDA on eight NVIDIA GPUs

I started on an L4, then tuned Qwen3.6-35B-A3B for seven more cards. The [20 changes shipped in Colibri 2.3.0](https://github.com/JustVugg/colibri/pull/3018).

Each card ran 16 tasks, from short prompts to an eight-turn chat. **Prompt processing was faster in 128 of 128 comparisons, and generation was faster in 127.** Across 384 paired runs, the scores for every possible next token matched exactly.

<details>
<summary>Results by GPU, test methods and the 20 CUDA pull requests</summary>

This series combines 13 CUDA optimizations developed on the L4 with 7 GPU profiles that select the fastest verified execution paths on each additional card. All eight ran the same Qwen3.6-35B-A3B INT4 checkpoint. [Start with PR #2979](https://github.com/JustVugg/colibri/pull/2979) · [Integration batch #3064](https://github.com/JustVugg/colibri/pull/3064)

### Results by GPU

For a 16,384-token prompt, the table shows median throughput on `dev` → the full CUDA stack. Each percentage is the median of the three paired run-to-run changes after warm-up, so it can differ slightly from the ratio of the two medians shown. Steady generation starts at the second decode step.

| GPU | Prefill (tok/s) | Steady generation (tok/s) | Measurements |
|---|---:|---:|---|
| L4 | 2,342.42 → 3,514.72 (+50.03%) | 61.55 → 66.28 (+7.66%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-l4-stack-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-l4-stack-2026-11-22/correctness.txt) |
| A100 SXM4 40 GB | 5,074.96 → 8,199.19 (+61.55%) | 100.57 → 132.43 (+31.57%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/correctness.txt) |
| RTX 3090 | 3,250.62 → 6,208.80 (+92.29%) | 140.19 → 148.33 (+5.63%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/correctness.txt) |
| RTX PRO 4000 Blackwell | 4,156.02 → 6,886.68 (+65.73%) | 133.65 → 136.01 (+1.90%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/correctness.txt) |
| RTX 4090 | 6,294.94 → 12,310.86 (+95.57%) | 162.51 → 180.89 (+11.31%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/correctness.txt) |
| RTX 5090 | 8,364.30 → 16,518.42 (+97.57%) | 243.65 → 253.42 (+4.09%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/correctness.txt) |
| RTX PRO 6000 Blackwell Server Edition | 11,747.75 → 20,490.22 (+74.38%) | 230.20 → 240.86 (+3.48%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/correctness.txt) |
| L40S | 5,551.93 → 10,889.04 (+96.94%) | 135.39 → 148.29 (+9.51%) | [16 workloads](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/base.md) · [FP32 and PPL](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/correctness.txt) |

Across fixed prompts from 64 to 16,384 tokens and an eight-turn chat, prefill improved in **128 of 128** GPU-workload comparisons (+21.5% to +210.4%) and steady generation in **127 of 128**. On the RTX PRO 4000, steady generation dipped by 0.37% on the eighth chat turn, but the full turn still finished faster. [RTX PRO 4000 measurements](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/base.md)

### How correctness was checked

I compared the pre-packaging full-stack build (local commit `da49a161`, later packaged into PRs #2979–#2998 and integrated at [`e8b1c9b3`](https://github.com/JustVugg/colibri/tree/e8b1c9b3f28c4724603e64a3a692f2e9d1141344)) with `dev` (`05245ef4`) on the same physical GPU for each pair. In **all 384 paired comparisons** (eight GPUs × 16 workloads × three runs), the full FP32 logits matched bit for bit after the prompt and at every generation step. A cold 64-token run on the RTX PRO 4000 alone checked 129 vectors of 248,320 logits each (32,033,280 FP32 values). [RTX PRO 4000 logit comparison](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/correctness.txt)

The separate perplexity check compared **128 continuation vectors per GPU, 1,024 across the eight cards**. The “FP32 and PPL” link in each table row gives that card’s vector counts and perplexity result.

The maintainer independently tested the integrated code on an RTX PRO 4000 Blackwell SFF Edition. A 9,870-token prompt took 2.4 seconds, down from 3.3, with the same generated text. [Maintainer’s integration test](https://github.com/JustVugg/colibri/pull/3064)

## CUDA pull requests in order

[Qwen3.6-35B-A3B INT4 results](#results-by-gpu) · [Integration PR](https://github.com/JustVugg/colibri/pull/3064)

Steps 1–13 compare each L4 change with the previous step, starting from `dev`. Steps 14–20 compare the full series with `dev` on each additional GPU.

<details>
<summary><strong>1–4</strong> · L4 · Prompt cache, routing, attention and transfers</summary>

| Step | Change | Evidence |
| ---: | --- | --- |
| 1 | [#2979 · Grow the Qwen3.6 prompt cache on NVIDIA L4](https://github.com/JustVugg/colibri/pull/2979) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-01-prompt-cache-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-01-prompt-cache-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-01-prompt-cache-2026-11-22/manifest.json) |
| 2 | [#2980 · Specialize CUDA routing for 256 experts](https://github.com/JustVugg/colibri/pull/2980) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-02-expert-routing-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-02-expert-routing-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-02-expert-routing-2026-11-22/manifest.json) |
| 3 | [#2981 · Tile prompt attention with Tensor Cores](https://github.com/JustVugg/colibri/pull/2981) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-03-attention-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-03-attention-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-03-attention-2026-11-22/manifest.json) |
| 4 | [#2982 · Overlap device-to-host copies with computation](https://github.com/JustVugg/colibri/pull/2982) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-04-device-copies-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-04-device-copies-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-04-device-copies-2026-11-22/manifest.json) |

</details>

<details>
<summary><strong>5–9</strong> · L4 · Projections, activation reuse and fused operations</summary>

| Step | Change | Evidence |
| ---: | --- | --- |
| 5 | [#2983 · Specialize short INT8 and FP32 projections](https://github.com/JustVugg/colibri/pull/2983) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-05-short-matmul-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-05-short-matmul-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-05-short-matmul-2026-11-22/manifest.json) |
| 6 | [#2984 · Tile native INT8 and INT4 prompt projections](https://github.com/JustVugg/colibri/pull/2984) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-06-tiled-matmul-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-06-tiled-matmul-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-06-tiled-matmul-2026-11-22/manifest.json) |
| 7 | [#2985 · Reuse packed activations within a CUDA frame](https://github.com/JustVugg/colibri/pull/2985) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-07-activation-reuse-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-07-activation-reuse-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-07-activation-reuse-2026-11-22/manifest.json) |
| 8 | [#2986 · Fuse SwiGLU with the shared expert projections](https://github.com/JustVugg/colibri/pull/2986) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-08-shared-expert-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-08-shared-expert-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-08-shared-expert-2026-11-22/manifest.json) |
| 9 | [#2987 · Fuse residual normalization and attention RoPE](https://github.com/JustVugg/colibri/pull/2987) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-09-normalization-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-09-normalization-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-09-normalization-2026-11-22/manifest.json) |

</details>

<details>
<summary><strong>10–13</strong> · L4 · DeltaNet, routed experts and long prompts</summary>

| Step | Change | Evidence |
| ---: | --- | --- |
| 10 | [#2988 · Tile DeltaNet convolution across input rows](https://github.com/JustVugg/colibri/pull/2988) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-10-deltanet-convolution-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-10-deltanet-convolution-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-10-deltanet-convolution-2026-11-22/manifest.json) |
| 11 | [#2989 · Prepare DeltaNet recurrence inputs in parallel](https://github.com/JustVugg/colibri/pull/2989) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-11-deltanet-recurrence-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-11-deltanet-recurrence-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-11-deltanet-recurrence-2026-11-22/manifest.json) |
| 12 | [#2990 · Tile routed-expert matmul by expert](https://github.com/JustVugg/colibri/pull/2990) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-12-expert-matmul-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-12-expert-matmul-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-12-expert-matmul-2026-11-22/manifest.json) |
| 13 | [#2991 · Split attention over long prefixes](https://github.com/JustVugg/colibri/pull/2991) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-2026-11-22/manifest.json) · [Full L4 run](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-l4-stack-2026-11-22/base.md) |

</details>

<details>
<summary><strong>14–20</strong> · GPU profiles · A100, GeForce RTX, RTX PRO and L40S</summary>

| Step | Change | Evidence |
| ---: | --- | --- |
| 14 | [#2992 · A100 SXM4 40 GB](https://github.com/JustVugg/colibri/pull/2992) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/manifest.json) |
| 15 | [#2993 · RTX 3090](https://github.com/JustVugg/colibri/pull/2993) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/manifest.json) |
| 16 | [#2994 · RTX PRO 4000 Blackwell](https://github.com/JustVugg/colibri/pull/2994) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/manifest.json) |
| 17 | [#2995 · RTX 4090](https://github.com/JustVugg/colibri/pull/2995) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/manifest.json) |
| 18 | [#2996 · RTX 5090](https://github.com/JustVugg/colibri/pull/2996) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/manifest.json) |
| 19 | [#2997 · RTX PRO 6000 Blackwell Server Edition](https://github.com/JustVugg/colibri/pull/2997) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/manifest.json) |
| 20 | [#2998 · L40S](https://github.com/JustVugg/colibri/pull/2998) | [Timings](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/base.md) · [FP32](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/correctness.txt) · [Manifest](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/manifest.json) |

</details>

</details>

## Inkling-2 Mini on CUDA

**Under review.** I optimized Inkling-2 Mini for one conversation at a time. Here are the median speed gains over the development build across 17 tasks per card. In these tests the text and next-token scores matched exactly.

| GPU | Reading the prompt | Generating the reply |
| --- | ---: | ---: |
| [NVIDIA L4](docs/experiments/inkling2-l4-review/19-inkling-exact/base.md) | +248% | +82% |
| [RTX PRO 6000 Blackwell Server Edition](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/base.md) | +433% | +65% |

<details>
<summary>Full measurements, output checks and the faster settings that changed the answers</summary>

I built a dedicated CUDA path for single conversations on NVIDIA L4, then extended it to the RTX PRO 6000 Blackwell Server Edition. Both proposals are under review. With Flash and IMMA off, the full changes preserved the generated text and every measured FP32 logit on both cards.

| GPU | Median prefill gain | Median generation gain | FP32 comparisons |
| --- | ---: | ---: | --- |
| [NVIDIA L4](docs/experiments/inkling2-l4-review/19-inkling-exact/base.md) | +248.18% | +82.06% | [2,103 vectors](docs/experiments/inkling2-l4-review/19-inkling-exact/correctness.txt) |
| [RTX PRO 6000 Blackwell Server Edition](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/base.md) | +432.54% | +65.24% | [8,412 vector pairs](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/correctness.txt) |

Each percentage is the median of 17 workload changes against the corresponding `dev` baseline. The reports cover the full builds measured before rebasing for review. They do not isolate the effect of any one PR.

### RTX PRO 6000 Blackwell Server Edition

On a cold 512-token prompt, prefill rose from **1,608 to 9,692 tokens/s** and generation from **57.5 to 97.6 tokens/s**. Both phases improved on all 17 workloads. The server build includes the changes through [#3314](https://github.com/JustVugg/colibri/pull/3314) and selects kernels separately for prefill and generation. It leaves the Workstation and Max-Q editions unchanged.

[Server Edition PR](https://github.com/JustVugg/colibri/pull/3358) · [All 68 paired comparisons](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/correctness.txt) · [Manifests and samples](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/manifests.md) · [Test results and limits](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/cuda-tests.md)

### NVIDIA L4

**[Results and correctness — start here](docs/experiments/inkling2-l4-review/README.md)** · [CUDA test inventory](docs/experiments/inkling2-l4-review/cuda-tests.md) · [Review PRs](docs/experiments/inkling2-l4-review/pull-requests.md)

| Configuration | Measurements on the L4 | Correctness |
|---|---|---|
| Inkling Mini, Flash and IMMA off | [Dev vs full branch · 17 workloads](docs/experiments/inkling2-l4-review/19-inkling-exact/base.md) | [17 texts and 2,103 FP32 vectors matched dev](docs/experiments/inkling2-l4-review/19-inkling-exact/correctness.txt) |
| Inkling Mini, Flash and IMMA on | [Dev vs full branch, and on vs off](docs/experiments/inkling2-l4-review/20-inkling-flash-imma/base.md) | [Changed outputs, numerical tolerances and CUPTI](docs/experiments/inkling2-l4-review/20-inkling-flash-imma/correctness.txt) |
| Qwen3.6-35B-A3B on the same code changes | [Dev vs full branch · 17 workloads](docs/experiments/inkling2-l4-review/qwen36-a3b/base.md) | [17 texts and 1,650 FP32 vectors matched dev](docs/experiments/inkling2-l4-review/qwen36-a3b/correctness.txt) |

With [Flash and IMMA enabled](https://github.com/JustVugg/colibri/pull/3315), median prompt throughput increased **33%** over the same L4 build with both off. The generated text and logits changed. The reduced-precision tests passed their numerical tolerances. Text quality remains unverified.

</details>

## Memory and startup

On an L4, Qwen3.8 filled the card so completely that the CPU had to take over. Leaving room for calculations cut the wait for the [first token on a long prompt](https://github.com/JustVugg/colibri/pull/2413) from **450 to 46 seconds**. On a shorter test, generation slowed by 2.1%.

I also worked on [Vulkan startup](https://github.com/JustVugg/colibri/pull/2422), [multi-turn chats](https://github.com/JustVugg/colibri/pull/2416) and how Colibri [counts available memory in Linux containers](https://github.com/JustVugg/colibri/pull/2397).

<details>
<summary>Seven examples with timings, trade-offs and code</summary>

## More work in upstream `main`

- **First token on a 74 GiB model.** On an L4, Qwen3.8 filled VRAM so tightly that the CPU had to take over. Leaving room for the GPU’s working buffers cut the wait for the first token of a 1,628-token prompt from **450.3 to 45.6 seconds**. On a short prose run, holding fewer experts on the card cost 2.1% in generation speed. [PR #2413](https://github.com/JustVugg/colibri/pull/2413) · [L4 benchmark](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen38-auto-tier-number-2026-10-26/long-prompt.txt#L568-L587)
- **Vulkan startup on the L4.** Qwen3.6 was still loading its experts after 15 minutes in all four attempts. Detecting how much VRAM the driver could map let the engine select staged uploads automatically. The experts were ready in **21 seconds**. [PR #2422](https://github.com/JustVugg/colibri/pull/2422) · [Startup log](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/vulkan-staged-small-window-2026-10-27/l4.txt#L38-L52)
- **A 35B GGUF on an 8 GB Mac.** The Metal graph gained support for reading quantized weights directly from a GGUF file. On the M1 Air, faster kernels took a 512-token prose prompt from **12.8 to 69.1 tokens/s** and generation from **5.22 to 7.48 tokens/s**, both against the first GGUF implementation. [GGUF support #2306](https://github.com/JustVugg/colibri/pull/2306) · [Kernel measurements #2307](https://github.com/JustVugg/colibri/pull/2307) · [GGUF benchmarks](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-gguf-metal-2026-10-19/README.md#the-kernels-the-change-before-against-this-one-on-the-gguf)
- **One GPU transfer per output on the RTX PRO 4000.** Qwen3.6 wrote 248,320 separate logits across the PCIe bus at each decode step. Collecting them on the card and copying them together raised generation from **74.7 to 145.1 tokens/s** with the same logits. The extra copy cost 0.6–0.7% on the L4. [PR #2421](https://github.com/JustVugg/colibri/pull/2421) · [Decode runs](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-cuda-lmhead-device-2026-10-27/pro4000-normal.txt#L604-L654)
- **Sampling a token on the M1.** The chat sampler used to sort all 248,320 probabilities at every draw. Sorting just the candidates brought the draw from **23.6 to 1.1 ms** (42.4 → 906.3 draws/s) on three Qwen3.6 replies at the gateway defaults. Every tested draw at those settings picked the same token as before. [PR #2012](https://github.com/JustVugg/colibri/pull/2012) · [Sampling benchmark](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-serve-sampler-2026-10-08/manifest.json)
- **An eight-turn agent session on the T4.** Keeping the RAM copies in sync as experts moved on and off the GPU cut a replay with tool calls from **71.6 to 43.1 seconds**. A separate five-turn chat with short follow-up prompts took 37.3 seconds on both builds. [PR #2416](https://github.com/JustVugg/colibri/pull/2416) · [Session timings](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-cuda-host-pool-follow-2026-10-26/sessions.txt#L117-L173)
- **Container memory limits on Linux.** In a container limited to 24.22 GB, colibri’s planner estimated 24.18 GB of available memory, up from 14.88 GB. A test process then allocated and touched 22.18 GB with zero OOM kills. The C memory reader now respects cgroup limits, and the planner counts reclaimable file cache after memory-mapped reads. [C reader #2396](https://github.com/JustVugg/colibri/pull/2396) · [Planner #2397](https://github.com/JustVugg/colibri/pull/2397)

</details>

## Qwen3.6 on Apple Silicon

My [first big project](https://github.com/JustVugg/colibri/pull/2298) was getting Qwen3.6 to use the GPU on my M1 MacBook Air. Most of the model stayed on disk. The Mac loaded the parts it needed as it went.

[Qwen-Image](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/qwenimage.c#L441-L458) calls the same Metal kernels. In the development version, [Qwen3.8](https://github.com/JustVugg/colibri/blob/091682090f710460d31278e7174257ba8e46056a/c/metal/qwen38.metal#L1-L6) includes code copied directly from them. It’s also one of [ten engines](https://github.com/JustVugg/colibri/pull/3352) that use the shared runtime.

<details>
<summary>MacBook Air measurements and where the Metal code went next</summary>

I started this work on my 8 GB MacBook Air. My [original Metal series](https://github.com/JustVugg/colibri/pull/2854) is in [upstream `main`](https://github.com/JustVugg/colibri/blob/main/c/qwen36_metal.m).

The graph runs the forward pass on the M1 GPU while the model’s routed experts stay on disk. A bounded cache loads the experts as each layer needs them, so the 35B model can run within 8 GB of unified memory. [Graph PR](https://github.com/JustVugg/colibri/pull/2298) · [Metal implementation guide](https://github.com/JustVugg/colibri/blob/main/docs/qwen36-metal.md)

Metal processed a 512-token prompt at **111 tokens/s**, against **3.13 tokens/s** on the CPU. The first decode step took **283 ms on Metal** and **1,032 ms on the CPU** (medians of four runs). The CPU and Metal runs produced different free-running outputs. In a separate test, both engines processed the same 1,024 continuation tokens one at a time. Metal ran at **8.79 tokens/s**, the CPU at **1.89**. Their mean negative log-likelihoods were 2.945 and 2.948 respectively. [Four-run timings](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-metal-graph-2026-10-05/summary.txt) · [Same-text comparison](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-metal-graph-2026-10-05/quality.txt)

### Where the Metal code went next

- **Qwen-Image · `main`.** The denoiser [calls two Qwen3.6 kernels directly](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/qwenimage.c#L441-L458). It uses `q36_dot_i8` for [signed INT8 projections](https://github.com/JustVugg/colibri/pull/3074) and `q36_dot_gq` for [weights kept in packed GGUF blocks](https://github.com/JustVugg/colibri/pull/3159).
- **Qwen3.8 · `dev`.** The [Qwen3.8 Metal source](https://github.com/JustVugg/colibri/blob/091682090f710460d31278e7174257ba8e46056a/c/metal/qwen38.metal#L1-L6) credits the Qwen3.6 prompt kernels and identifies the code copied unchanged for GGUF block decoding and matrix multiplication. The three functions are `q36_gq_four`, `q36_gq_mm_step` and `q36_dot_gq_mm`.
- **Shared runtime · `dev`.** The Colibri team built [a Metal backend for 10 engines](https://github.com/JustVugg/colibri/pull/3352) on the Qwen3.6 runtime. It [reuses command batches and GGUF kernels](https://github.com/JustVugg/colibri/blob/7ad6b10fe3c1b8f8977bd784cc9b71d2d2ff1053/c/vk_metal.c#L1-L13). Qwen3.8 is one of those ten, alongside Inkling-2, Kimi K3, DeepSeek V4 and others.

</details>

<details>
<summary>Other work under review and release history</summary>

I tested [CUDA support for Qwen3.6 in GGUF format](https://github.com/JustVugg/colibri/pull/3075) on the same eight NVIDIA cards and [isolated Python tests](https://github.com/JustVugg/colibri/pull/3316) from local settings.

## Qwen3.6 GGUF profiles under review

In a separate [eight-GPU study](https://github.com/JustVugg/colibri/pull/3075), I tested the CUDA profiles with the single-file Qwen3.6-35B-A3B UD-Q4_K_XL GGUF. Across the eight cards, median prefill gains ranged from **30.03% to 91.52%**. All 17 workloads on each card matched that card’s reference FP32 logits. The PR records the revision tested on each GPU and the timing variability.

| Upstream status · 16 December 2026 | Work |
| --- | --- |
| [65 of my PRs in `main`](UPSTREAM-PRS.md) | 45 by [v2.2.0](https://github.com/JustVugg/colibri/pull/2965), then the [20 Qwen3.6 CUDA changes](https://github.com/JustVugg/colibri/pull/3064) in [v2.3.0](https://github.com/JustVugg/colibri/pull/3018). |
| [Runtime reuse on `dev`](https://github.com/JustVugg/colibri/pull/3352) | The Colibri team built on my Qwen3.6 Metal runtime to bring 10 more engines to Apple GPUs. |
| [23 of my PRs open](https://github.com/JustVugg/colibri/pulls?q=is%3Apr+author%3ACoTi1938+is%3Aopen) | [20 steps for the L4](docs/experiments/inkling2-l4-review/pull-requests.md), [RTX PRO 6000 Server Edition](https://github.com/JustVugg/colibri/pull/3358), [Qwen3.6 GGUF profiles](https://github.com/JustVugg/colibri/pull/3075) and [Python test isolation](https://github.com/JustVugg/colibri/pull/3316). |

</details>

For installation, supported models, and releases, see the [upstream README](https://github.com/JustVugg/colibri/blob/main/README.md). You can reach me at [coti1938@icloud.com](mailto:coti1938@icloud.com).
