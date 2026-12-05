# My 65 pull requests in upstream `main`

Checked against [colibri `main` at `2a89b1db`](https://github.com/JustVugg/colibri/commit/2a89b1db88c2dac71d365c11385522da45e2e3b3): every PR below was authored by CoTi1938, and each PR’s merge commit is an ancestor of that revision. The sections show when the changes reached `main`, not separate development branches.

[Back to the benchmarks](README.md#results-by-gpu)

## 45 PRs already in main by v2.2.0

- [#2009](https://github.com/JustVugg/colibri/pull/2009) — expert_ffn: NEON path for the INT4 repack of qwen36 experts
- [#2012](https://github.com/JustVugg/colibri/pull/2012) — qwen36: serve sampler without sorting the whole vocabulary
- [#2013](https://github.com/JustVugg/colibri/pull/2013) — qwen36: read the embedding rows in place from the checkpoint
- [#2014](https://github.com/JustVugg/colibri/pull/2014) — qwen36: canonical.qc, the dense trunk converted once
- [#2015](https://github.com/JustVugg/colibri/pull/2015) — qwen36: Metal kernels and their test
- [#2016](https://github.com/JustVugg/colibri/pull/2016) — qwen36: the expert cache and loaders of the Metal engine
- [#2298](https://github.com/JustVugg/colibri/pull/2298) — qwen36: the Metal graph, the forward pass on the GPU
- [#2299](https://github.com/JustVugg/colibri/pull/2299) — qwen36: experts.qc, the Metal graph's expert slots on disk
- [#2300](https://github.com/JustVugg/colibri/pull/2300) — qwen36: read ahead only the six likeliest guessed experts
- [#2301](https://github.com/JustVugg/colibri/pull/2301) — qwen36: fast experts, fewer expert reads in decode
- [#2302](https://github.com/JustVugg/colibri/pull/2302) — qwen36: speculative decoding with the MTP head on the Metal graph
- [#2303](https://github.com/JustVugg/colibri/pull/2303) — qwen36: fast experts keep the middle ranks that were guessed or cached
- [#2304](https://github.com/JustVugg/colibri/pull/2304) — qwen36: copy the next layer's guessed experts beside the cache in decode
- [#2305](https://github.com/JustVugg/colibri/pull/2305) — qwen36: Metal kernels for ggml blocks
- [#2306](https://github.com/JustVugg/colibri/pull/2306) — qwen36: the Metal graph reads a GGUF
- [#2307](https://github.com/JustVugg/colibri/pull/2307) — qwen36: faster Metal kernels for GGUF blocks
- [#2308](https://github.com/JustVugg/colibri/pull/2308) — qwen36: keep a GGUF's dense matrices in memory through a prompt
- [#2361](https://github.com/JustVugg/colibri/pull/2361) — cuda_tier_engines.sh: make the MiMo fixture on a clean clone
- [#2377](https://github.com/JustVugg/colibri/pull/2377) — qwen36 cuda tier: promote planar int4 experts on the chain
- [#2378](https://github.com/JustVugg/colibri/pull/2378) — docs: qwen38 CUDA allowance and GGUF warm start, Vulkan in NVIDIA containers
- [#2379](https://github.com/JustVugg/colibri/pull/2379) — qwen38: the CUDA warm start says when it had no history
- [#2385](https://github.com/JustVugg/colibri/pull/2385) — qwen36 CUDA chain: one kernel for small grid copies, one ids copy a frame
- [#2392](https://github.com/JustVugg/colibri/pull/2392) — qwen36 CUDA chain: the MTP head's draft picked on the device
- [#2395](https://github.com/JustVugg/colibri/pull/2395) — qwen38 CUDA chain: up to 128 promotions a forward, with a brake
- [#2396](https://github.com/JustVugg/colibri/pull/2396) — compat_meminfo_gb: a container's cgroup limit bounds the RAM it reports
- [#2397](https://github.com/JustVugg/colibri/pull/2397) — resource_plan: a cgroup's active file cache is room too
- [#2398](https://github.com/JustVugg/colibri/pull/2398) — test_setup_flow: the server cleanup waits for the stand-in to exit
- [#2406](https://github.com/JustVugg/colibri/pull/2406) — qwen36: trunk probe times the CPU on ten projections, not one cached in L3
- [#2407](https://github.com/JustVugg/colibri/pull/2407) — spec gate: measure T(1) at a fixed MTP depth, skip drafts that can't pay
- [#2408](https://github.com/JustVugg/colibri/pull/2408) — qwen36 CUDA chain: the MTP head scores 16000 tokens, not 248320
- [#2413](https://github.com/JustVugg/colibri/pull/2413) — resource_plan: --auto-tier lets the qwen CUDA tier size each card
- [#2414](https://github.com/JustVugg/colibri/pull/2414) — qwen38: the CUDA warm start reads its experts in file order
- [#2415](https://github.com/JustVugg/colibri/pull/2415) — kimi_k3, deepseek_v4: budget RAM through compat_mem_available_gb
- [#2416](https://github.com/JustVugg/colibri/pull/2416) — qwen36 CUDA tier: the host pool follows the card's residents
- [#2417](https://github.com/JustVugg/colibri/pull/2417) — qwen36 CUDA chain: no promotion brake without a heat file
- [#2418](https://github.com/JustVugg/colibri/pull/2418) — qwen38 CUDA chain: 2048 rows a prompt chunk, not 512
- [#2421](https://github.com/JustVugg/colibri/pull/2421) — qwen36 CUDA chain: the head writes its logits on the card, then copies them
- [#2422](https://github.com/JustVugg/colibri/pull/2422) — vulkan: stage uploads when the mapped window is under 9/10 of the heap
- [#2423](https://github.com/JustVugg/colibri/pull/2423) — qwen36 CUDA tier: spread the warm start over the layers (no heat file)
- [#2424](https://github.com/JustVugg/colibri/pull/2424) — qwen36 CUDA chain: two banks to stage a prompt chunk's experts
- [#2425](https://github.com/JustVugg/colibri/pull/2425) — vulkan: do not ask again for a block the driver refused
- [#2428](https://github.com/JustVugg/colibri/pull/2428) — qwen36 CUDA chain: a short prompt chunk copies only its routed experts
- [#2433](https://github.com/JustVugg/colibri/pull/2433) — qwen36 CUDA tier: the host pool holds the residents' RAM copies too
- [#2434](https://github.com/JustVugg/colibri/pull/2434) — CUDA chain: the prompt attention stages K and V with 16-byte loads
- [#2453](https://github.com/JustVugg/colibri/pull/2453) — CUDA chain: cc_attn_f2 on sm_75 too

## 20 CUDA PRs included in the next main merge (#3018)

- [#2979](https://github.com/JustVugg/colibri/pull/2979) — Grow the Qwen3.6 prompt cache on NVIDIA L4
- [#2980](https://github.com/JustVugg/colibri/pull/2980) — Specialize CUDA routing for 256 experts
- [#2981](https://github.com/JustVugg/colibri/pull/2981) — Tile prompt attention with Tensor Cores
- [#2982](https://github.com/JustVugg/colibri/pull/2982) — Overlap device-to-host copies with computation
- [#2983](https://github.com/JustVugg/colibri/pull/2983) — Specialize short INT8 and FP32 projections
- [#2984](https://github.com/JustVugg/colibri/pull/2984) — Tile native INT8 and INT4 prompt projections
- [#2985](https://github.com/JustVugg/colibri/pull/2985) — Reuse packed activations within a CUDA frame
- [#2986](https://github.com/JustVugg/colibri/pull/2986) — Fuse SwiGLU with the shared expert projections
- [#2987](https://github.com/JustVugg/colibri/pull/2987) — Fuse residual normalization and attention RoPE
- [#2988](https://github.com/JustVugg/colibri/pull/2988) — Tile DeltaNet convolution across input rows
- [#2989](https://github.com/JustVugg/colibri/pull/2989) — Prepare DeltaNet recurrence inputs in parallel
- [#2990](https://github.com/JustVugg/colibri/pull/2990) — Tile routed-expert matmul by expert
- [#2991](https://github.com/JustVugg/colibri/pull/2991) — Split attention over long prefixes
- [#2992](https://github.com/JustVugg/colibri/pull/2992) — Select the Qwen3.6 CUDA paths for A100 SXM4 40 GB
- [#2993](https://github.com/JustVugg/colibri/pull/2993) — Select the Qwen3.6 CUDA paths for RTX 3090
- [#2994](https://github.com/JustVugg/colibri/pull/2994) — Select the Qwen3.6 CUDA paths for RTX PRO 4000 Blackwell
- [#2995](https://github.com/JustVugg/colibri/pull/2995) — Select the Qwen3.6 CUDA paths for RTX 4090
- [#2996](https://github.com/JustVugg/colibri/pull/2996) — Select the Qwen3.6 CUDA paths for RTX 5090
- [#2997](https://github.com/JustVugg/colibri/pull/2997) — Select the Qwen3.6 CUDA paths for RTX PRO 6000 Blackwell Server Edition
- [#2998](https://github.com/JustVugg/colibri/pull/2998) — Select the Qwen3.6 CUDA paths for L40S
