# My work on Colibri

I work on [Colibri](https://github.com/JustVugg/colibri) with a lot of help from LLMs. I test how fast models run on different machines, how much memory they need and whether the changes affect their answers.

[65 pull requests in the main branch](UPSTREAM-PRS.md) · [23 under review as of 16 December 2026](https://github.com/JustVugg/colibri/pulls?q=is%3Apr+author%3ACoTi1938+is%3Aopen)

## CUDA on eight NVIDIA GPUs

I started on an L4, then tuned Qwen3.6-35B-A3B for seven more cards. The [20 changes shipped in Colibri 2.3.0](https://github.com/JustVugg/colibri/pull/3018).

Each card ran 16 tasks, from short prompts to an eight-turn chat. **Prompt processing was faster in 128 of 128 comparisons, and generation was faster in 127.** Across 384 paired runs, the scores for every possible next token matched exactly.

<details>
<summary>Which cards gained the most? See the tests and all 20 changes</summary>

### Results by GPU

On a 16,384-token prompt, the **RTX 5090** saw the biggest gain while reading the prompt. It went from 8,364 to 16,518 tokens/s. The **A100** gained the most while writing the reply, from 100.57 to 132.43 tokens/s. Click a card for the raw speeds and all 16 tasks.

| GPU | Prompt speed | Reply speed | Output |
| --- | ---: | ---: | --- |
| [L4](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-l4-stack-2026-11-22/base.md) | +50.03% | +7.66% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-l4-stack-2026-11-22/correctness.txt) |
| [A100 SXM4 40 GB](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/base.md) | +61.55% | +31.57% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/correctness.txt) |
| [RTX 3090](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/base.md) | +92.29% | +5.63% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/correctness.txt) |
| [RTX PRO 4000 Blackwell](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/base.md) | +65.73% | +1.90% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/correctness.txt) |
| [RTX 4090](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/base.md) | +95.57% | +11.31% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/correctness.txt) |
| [RTX 5090](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/base.md) | +97.57% | +4.09% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/correctness.txt) |
| [RTX PRO 6000 Blackwell Server Edition](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/base.md) | +74.38% | +3.48% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/correctness.txt) |
| [L40S](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/base.md) | +96.94% | +9.51% | [Check scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/correctness.txt) |

After warming up each card, I ran each task three times on both builds with the same Qwen3.6-35B-A3B INT4 model. I calculated the percentage change for each pair and took the middle value. Reply speed starts at the second token.

**The exception in the full comparison.** On the eighth chat turn, the [RTX PRO 4000](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/base.md) generated tokens 0.37% more slowly. It still finished the turn sooner because it read the prompt faster.

### How correctness was checked

I compared the two builds on the same physical card. After the prompt and after each new token, I checked every score the model assigned to the next token. All 384 pairs matched bit for bit. The [RTX PRO 4000 report](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/correctness.txt) shows what that means for one short prompt alone — 129 sets of 248,320 scores. Each card’s report also checks how well the model predicted the same 128 tokens of text.

I tested `da49a161` against `05245ef4` before splitting the changes into pull requests. After [integration](https://github.com/JustVugg/colibri/tree/e8b1c9b3f28c4724603e64a3a692f2e9d1141344), the [maintainer tried a separate test](https://github.com/JustVugg/colibri/pull/3064) on an RTX PRO 4000 SFF. A 9,870-token prompt took 2.4 seconds instead of 3.3 and produced the same text.

### CUDA pull requests in order

I started with [the L4 cache](https://github.com/JustVugg/colibri/pull/2979) and tested each change against the step before it. Steps 1–13 show how the median speed changed on the 16,384-token prompt. These were separate runs from the [eight-card comparison](#results-by-gpu). [See how the series was merged.](https://github.com/JustVugg/colibri/pull/3064)

<details>
<summary><strong>1–4</strong> · Reading prompts and moving data</summary>

The L4 can keep calculating while it sends results back to the CPU. That change alone raised prompt speed by 7.62% over step 3 on the long prompt.

| PR | What changed | Prompt speed | Test files |
| --- | --- | ---: | --- |
| [#2979](https://github.com/JustVugg/colibri/pull/2979) | Grow the conversation cache without losing earlier tokens | +1.99% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-01-prompt-cache-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-01-prompt-cache-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-01-prompt-cache-2026-11-22/manifest.json) |
| [#2980](https://github.com/JustVugg/colibri/pull/2980) | Choose among 256 experts in one GPU operation | +1.03% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-02-expert-routing-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-02-expert-routing-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-02-expert-routing-2026-11-22/manifest.json) |
| [#2981](https://github.com/JustVugg/colibri/pull/2981) | Process attention in blocks on Tensor Cores | +11.29% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-03-attention-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-03-attention-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-03-attention-2026-11-22/manifest.json) |
| [#2982](https://github.com/JustVugg/colibri/pull/2982) | Run calculations while results travel back to the CPU | +7.62% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-04-device-copies-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-04-device-copies-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-04-device-copies-2026-11-22/manifest.json) |

</details>

<details>
<summary><strong>5–9</strong> · Combining calculations and reusing inputs</summary>

Step 6 improved long-prompt speed by 14.86%. Reusing inputs in step 7 then cost 4.77% on that same test. These are measured changes between runs. Small differences can fall within normal timing variation.

| PR | What changed | Prompt speed | Test files |
| --- | --- | ---: | --- |
| [#2983](https://github.com/JustVugg/colibri/pull/2983) | Use smaller kernels for short projections | -0.11% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-05-short-matmul-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-05-short-matmul-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-05-short-matmul-2026-11-22/manifest.json) |
| [#2984](https://github.com/JustVugg/colibri/pull/2984) | Process blocks of 8-bit and 4-bit weights on Tensor Cores | +14.86% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-06-tiled-matmul-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-06-tiled-matmul-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-06-tiled-matmul-2026-11-22/manifest.json) |
| [#2985](https://github.com/JustVugg/colibri/pull/2985) | Prepare each input once and reuse it across projections | -4.77% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-07-activation-reuse-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-07-activation-reuse-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-07-activation-reuse-2026-11-22/manifest.json) |
| [#2986](https://github.com/JustVugg/colibri/pull/2986) | Combine the shared expert’s gate, up projection and activation | -0.05% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-08-shared-expert-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-08-shared-expert-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-08-shared-expert-2026-11-22/manifest.json) |
| [#2987](https://github.com/JustVugg/colibri/pull/2987) | Combine normalization with adjacent operations | +0.78% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-09-normalization-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-09-normalization-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-09-normalization-2026-11-22/manifest.json) |

</details>

<details>
<summary><strong>10–13</strong> · Grouping tokens and handling long conversations</summary>

Grouping tokens by expert helped most here. Splitting attention in step 13 barely changed the long-prompt result, but reading the 35 new tokens on chat turn eight slowed by 7.58%.

| PR | What changed | Prompt speed | Test files |
| --- | --- | ---: | --- |
| [#2988](https://github.com/JustVugg/colibri/pull/2988) | Process several rows of the DeltaNet convolution together | +0.25% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-10-deltanet-convolution-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-10-deltanet-convolution-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-10-deltanet-convolution-2026-11-22/manifest.json) |
| [#2989](https://github.com/JustVugg/colibri/pull/2989) | Prepare inputs in parallel before updating the state in order | +0.41% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-11-deltanet-recurrence-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-11-deltanet-recurrence-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-11-deltanet-recurrence-2026-11-22/manifest.json) |
| [#2990](https://github.com/JustVugg/colibri/pull/2990) | Group tokens that need the same expert | +13.38% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-12-expert-matmul-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-12-expert-matmul-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-12-expert-matmul-2026-11-22/manifest.json) |
| [#2991](https://github.com/JustVugg/colibri/pull/2991) | Split attention over a long chat history into parallel tasks | -0.06% | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-2026-11-22/manifest.json) · [Full L4 test](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-13-long-context-attention-l4-stack-2026-11-22/base.md) |

</details>

<details>
<summary><strong>14–20</strong> · Choosing settings for seven more cards</summary>

Each card uses a different combination of the earlier changes. The links compare the complete build with the original on that card. They do not measure the effect of the settings alone.

| PR | Card and change | Test files |
| --- | --- | --- |
| [#2992](https://github.com/JustVugg/colibri/pull/2992) | A100 SXM4 40 GB — overlap calculations and transfers | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-14-a100-sxm4-40gb-2026-11-22/manifest.json) |
| [#2993](https://github.com/JustVugg/colibri/pull/2993) | RTX 3090 — size the cache for recurring chat turns | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-15-rtx-3090-2026-11-22/manifest.json) |
| [#2994](https://github.com/JustVugg/colibri/pull/2994) | RTX PRO 4000 — combine normalization steps in both phases | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-16-rtx-pro-4000-2026-11-22/manifest.json) |
| [#2995](https://github.com/JustVugg/colibri/pull/2995) | RTX 4090 — choose attention based on how much text is new | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-17-rtx-4090-2026-11-22/manifest.json) |
| [#2996](https://github.com/JustVugg/colibri/pull/2996) | RTX 5090 — tune reading and generation separately | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-18-rtx-5090-2026-11-22/manifest.json) |
| [#2997](https://github.com/JustVugg/colibri/pull/2997) | RTX PRO 6000 Server — pack expert inputs and overlap projections | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-19-rtx-pro-6000-server-2026-11-22/manifest.json) |
| [#2998](https://github.com/JustVugg/colibri/pull/2998) | L40S — reuse inputs for the prompt sizes tested | [Speed](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/base.md) · [Scores](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/correctness.txt) · [Setup](https://github.com/JustVugg/colibri/blob/e8b1c9b3f28c4724603e64a3a692f2e9d1141344/docs/experiments/qwen36-cuda-20-l40s-2026-11-22/manifest.json) |

</details>

</details>

## Inkling-2 Mini on CUDA

**Under review.** I optimized Inkling-2 Mini for one conversation at a time. Here are the median speed gains over the development build across 17 tasks per card. In these tests the text and next-token scores matched exactly.

| GPU | Reading the prompt | Generating the reply |
| --- | ---: | ---: |
| [NVIDIA L4](docs/experiments/inkling2-l4-review/19-inkling-exact/base.md) | +248% | +82% |
| [RTX PRO 6000 Blackwell Server Edition](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/base.md) | +433% | +65% |

<details>
<summary>Which settings preserved the answers, and which changed them?</summary>

**The numbers above use the version that preserved the answers.** I left two options for lower-precision arithmetic, Flash and IMMA, off. I ran 17 tasks per card and compared each one with the development build on that same card.

- **[NVIDIA L4](docs/experiments/inkling2-l4-review/19-inkling-exact/base.md).** All 17 replies matched. I also compared [2,103 sets of next-token scores](docs/experiments/inkling2-l4-review/19-inkling-exact/correctness.txt) and found no differences.
- **[RTX PRO 6000 Blackwell Server Edition](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/base.md).** I ran four pairs per task. The text and [all 8,412 pairs of scores](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/correctness.txt) matched exactly. The [server version](https://github.com/JustVugg/colibri/pull/3358) builds on [the L4 changes](https://github.com/JustVugg/colibri/pull/3314) and chooses how to read the prompt and generate the reply separately.
- **[Qwen3.6 on the L4](docs/experiments/inkling2-l4-review/qwen36-a3b/base.md).** I tested a second model because the two models share some code. All [17 replies and 1,650 sets of scores](docs/experiments/inkling2-l4-review/qwen36-a3b/correctness.txt) matched.

**What happened when I lowered the precision?** With [both options enabled](https://github.com/JustVugg/colibri/pull/3315) on the L4, the model read prompts [33% faster at the median](docs/experiments/inkling2-l4-review/20-inkling-flash-imma/base.md) than the same build with them off. Reply speed changed by about 1% either way. The [scores and text changed](docs/experiments/inkling2-l4-review/20-inkling-flash-imma/correctness.txt). I haven’t tested whether the replies were better or worse.

These results cover the full builds I measured before preparing the PRs for review. They don’t tell us how much any one change contributed.

[L4 test guide](docs/experiments/inkling2-l4-review/README.md) · [CUDA tests](docs/experiments/inkling2-l4-review/cuda-tests.md) · [Review order](docs/experiments/inkling2-l4-review/pull-requests.md) · [Server runs](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/manifests.md) · [Server test limits](https://github.com/CoTi1938/colibri/blob/5833f2df3856e32f50bba6fb5b8a4f8b434391bf/docs/experiments/inkling2-pro6000-server-2026-12-10/cuda-tests.md)

</details>

## Memory and startup

On an L4, Qwen3.8 filled the card so completely that the CPU had to take over. Leaving room for calculations cut the wait for the [first token on a long prompt](https://github.com/JustVugg/colibri/pull/2413) from **450 to 46 seconds**. On a shorter test, generation slowed by 2.1%.

I also worked on [Vulkan startup](https://github.com/JustVugg/colibri/pull/2422), [multi-turn chats](https://github.com/JustVugg/colibri/pull/2416) and how Colibri [counts available memory in Linux containers](https://github.com/JustVugg/colibri/pull/2397).

<details>
<summary>Where time went, and when a change made things slower</summary>

### Making room for the model

**A 74 GiB model on the L4.** I [kept fewer parts of Qwen3.8 on the card](https://github.com/JustVugg/colibri/pull/2413) so it had room to process the prompt. The first token took 45.6 seconds instead of 450.3 on [a 1,628-token prompt](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen38-auto-tier-number-2026-10-26/long-prompt.txt#L568-L587). On a short prose sample, keeping fewer experts in memory reduced generation speed by 2.1%.

**Vulkan startup.** Qwen3.6 was still loading after 15 minutes in all four attempts. I changed Colibri to [check how much memory the driver could make available at once](https://github.com/JustVugg/colibri/pull/2422) and transfer the weights in stages when necessary. [The same L4 was ready in 21 seconds.](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/vulkan-staged-small-window-2026-10-27/l4.txt#L38-L52)

**Linux containers.** Colibri thought it could use 14.88 GB in a container limited to 24.22 GB. After I [accounted for the container limit](https://github.com/JustVugg/colibri/pull/2396) and [counted cached files Linux could release](https://github.com/JustVugg/colibri/pull/2397), it estimated 24.18 GB. A test process successfully used 22.18 GB.

### Cutting repeated work

- **RTX PRO 4000.** I [sent 248,320 scores back together](https://github.com/JustVugg/colibri/pull/2421) after each token. Generation rose from [74.7 to 145.1 tokens/s](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-cuda-lmhead-device-2026-10-27/pro4000-normal.txt#L604-L654) with identical scores. The extra copy slowed the L4 by 0.6–0.7%.
- **T4.** Keeping [copies in system memory up to date](https://github.com/JustVugg/colibri/pull/2416) cut an eight-turn chat with tool calls from [71.6 to 43.1 seconds](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-cuda-host-pool-follow-2026-10-26/sessions.txt#L117-L173). A shorter chat still took 37.3 seconds in both versions.
- **MacBook Air.** I [sorted only the candidates for the next token](https://github.com/JustVugg/colibri/pull/2012). In three replies at the default settings, selection time fell from [23.6 to 1.1 ms](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-serve-sampler-2026-10-08/manifest.json) and every choice stayed the same.

</details>

## Qwen3.6 on Apple Silicon

My [first big project](https://github.com/JustVugg/colibri/pull/2298) was getting Qwen3.6 to use the GPU on my M1 MacBook Air. Most of the model stayed on disk. The Mac loaded the parts it needed as it went.

[Qwen-Image](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/qwenimage.c#L441-L458) calls the same Metal kernels. In the development version, [Qwen3.8](https://github.com/JustVugg/colibri/blob/091682090f710460d31278e7174257ba8e46056a/c/metal/qwen38.metal#L1-L6) includes code copied directly from them. It’s also one of [ten engines](https://github.com/JustVugg/colibri/pull/3352) that use the shared runtime.

<details>
<summary>How the 8 GB Mac handled a 35B model, with CPU and GPU results</summary>

Qwen3.6 uses different parts of the model, called *experts*, for different tokens. My [Metal implementation](https://github.com/JustVugg/colibri/pull/2298) keeps a small set of experts in memory. When the model asks for a missing one, Colibri reads it from disk.

### What changed on the M1?

| Test | CPU | Metal |
| --- | ---: | ---: |
| Read a 512-token prompt | 3.13 tokens/s | 111 tokens/s |
| Compute the first token after the prompt | 1,032 ms | 283 ms |
| Process the same 1,024 follow-up tokens one at a time | 1.89 tokens/s | 8.79 tokens/s |

The first two rows show [medians of four runs](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-metal-graph-2026-10-05/summary.txt). When I let the two versions write freely, their replies differed. For the last row, I fed both versions [the same text](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-metal-graph-2026-10-05/quality.txt) so they had to do the same work. The last row measures replay speed. It can’t tell us which version writes a better answer.

**What about a model downloaded as a GGUF file?** I added [direct support for the compressed weights](https://github.com/JustVugg/colibri/pull/2306), then [sped up the GPU calculations](https://github.com/JustVugg/colibri/pull/2307). Against that first GGUF version, the [512-token test](https://github.com/JustVugg/colibri/blob/e479104ae01bdc40ce81e675299b1d230891b321/docs/experiments/qwen36-gguf-metal-2026-10-19/README.md#the-kernels-the-change-before-against-this-one-on-the-gguf) went from 12.8 to 69.1 tokens/s for reading and from 5.22 to 7.48 for generation.

### Where the Metal code went next

- **Qwen-Image** [calls the original code](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/qwenimage.c#L441-L458) for [8-bit weights](https://github.com/JustVugg/colibri/pull/3074) and [compressed GGUF weights](https://github.com/JustVugg/colibri/pull/3159). Both are in `main`.
- **Qwen3.8** [copied three functions directly](https://github.com/JustVugg/colibri/blob/091682090f710460d31278e7174257ba8e46056a/c/metal/qwen38.metal#L1-L6) to read compressed weights and multiply matrices on the GPU.
- **Ten engines, including Qwen3.8,** use [a shared backend](https://github.com/JustVugg/colibri/pull/3352) that [builds on the original runtime](https://github.com/JustVugg/colibri/blob/7ad6b10fe3c1b8f8977bd784cc9b71d2d2ff1053/c/vk_metal.c#L1-L13). This and the Qwen3.8 copy are on `dev`.

[Original contributions](https://github.com/JustVugg/colibri/pull/2854) · [Runtime source](https://github.com/JustVugg/colibri/blob/main/c/qwen36_metal.m) · [Implementation guide](https://github.com/JustVugg/colibri/blob/main/docs/qwen36-metal.md)

</details>

<details>
<summary>Which changes have shipped? Which are still open?</summary>

**In the main branch.** [65 of my pull requests](UPSTREAM-PRS.md) have shipped. The first 45 were in Colibri by [version 2.2.0](https://github.com/JustVugg/colibri/pull/2965). The [20 CUDA changes for Qwen3.6](https://github.com/JustVugg/colibri/pull/3064) followed in [2.3.0](https://github.com/JustVugg/colibri/pull/3018).

**Under review on 16 December 2026.** The [23 open pull requests](https://github.com/JustVugg/colibri/pulls?q=is%3Apr+author%3ACoTi1938+is%3Aopen) break down into three projects.

- **Inkling-2 Mini (21).** The [20 L4 steps](docs/experiments/inkling2-l4-review/pull-requests.md) build on one another. The [RTX PRO 6000 Server Edition version](https://github.com/JustVugg/colibri/pull/3358) branches off after step 19.
- **Qwen3.6 (1).** I tested [the UD-Q4_K_XL GGUF file](https://github.com/JustVugg/colibri/pull/3075) on eight GPUs. Each ran 17 tasks. The median gains in prompt speed ranged from 30% to 92% across cards. Each card matched its own reference scores. I tested different revisions on different cards, as shown in [the results by GPU](https://github.com/JustVugg/colibri/pull/3075).
- **Python tests (1).** On Linux, a package called `tests` blocked 11 of Colibri’s test modules from loading. I [fixed the imports](https://github.com/JustVugg/colibri/pull/3316) and gave memory tests consistent inputs so their results didn’t depend on how much RAM happened to be free.

</details>

For installation, supported models, and releases, see the [upstream README](https://github.com/JustVugg/colibri/blob/main/README.md). You can reach me at [coti1938@icloud.com](mailto:coti1938@icloud.com).
