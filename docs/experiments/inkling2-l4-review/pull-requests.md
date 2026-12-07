# Pull requests in integration order

[Results and correctness](README.md) · [NVIDIA test inventory](cuda-tests.md) · [Mac integration checks](integration.md)

The upstream PRs are ready for review against `JustVugg/colibri:dev` (base at submission: `34321d36`). The branches are stacked: use **Changes in this step** in each description to isolate its diff. The duplicate PRs on the fork were closed without merging. The Python fix is independent.

| Step | Change | Upstream PR | Closed fork copy |
|---:|---|---|
| 01 | check-env: check environment variables in CUDA headers | [#3296](https://github.com/JustVugg/colibri/pull/3296) | [#19](https://github.com/CoTi1938/colibri/pull/19) |
| 02 | tokenizer: index added tokens by first byte and reuse encodings for short pieces | [#3297](https://github.com/JustVugg/colibri/pull/3297) | [#20](https://github.com/CoTi1938/colibri/pull/20) |
| 03 | qwen36: preload CUDA modules when the L4 profile is selected | [#3298](https://github.com/JustVugg/colibri/pull/3298) | [#21](https://github.com/CoTi1938/colibri/pull/21) |
| 04 | cuda: skip the current-device query when no card supports PDL | [#3299](https://github.com/JustVugg/colibri/pull/3299) | [#22](https://github.com/CoTi1938/colibri/pull/22) |
| 05 | inkling2: prepare access to the dedicated path on L4 | [#3300](https://github.com/JustVugg/colibri/pull/3300) | [#23](https://github.com/CoTi1938/colibri/pull/23) |
| 06 | inkling2: prepare buffers and views for the dedicated path on L4 | [#3301](https://github.com/JustVugg/colibri/pull/3301) | [#24](https://github.com/CoTi1938/colibri/pull/24) |
| 07 | inkling2: bring state back to the host when needed on L4 | [#3302](https://github.com/JustVugg/colibri/pull/3302) | [#25](https://github.com/CoTi1938/colibri/pull/25) |
| 08 | inkling2: parallelize the softcap and greedy token search on L4 | [#3303](https://github.com/JustVugg/colibri/pull/3303) | [#26](https://github.com/CoTi1938/colibri/pull/26) |
| 09 | inkling2: reorder Q8_0 and NVFP4 weights on L4 | [#3304](https://github.com/JustVugg/colibri/pull/3304) | [#27](https://github.com/CoTi1938/colibri/pull/27) |
| 10 | inkling2: compute prompt embeddings and projections on the device on L4 | [#3305](https://github.com/JustVugg/colibri/pull/3305) | [#28](https://github.com/CoTi1938/colibri/pull/28) |
| 11 | inkling2: fuse prompt convolutions, normalizations and K/V writes on L4 | [#3306](https://github.com/JustVugg/colibri/pull/3306) | [#29](https://github.com/CoTi1938/colibri/pull/29) |
| 12 | inkling2: specialize prompt and decode attention on L4 | [#3307](https://github.com/JustVugg/colibri/pull/3307) | [#30](https://github.com/CoTi1938/colibri/pull/30) |
| 13 | inkling2: enable the dedicated single-conversation path on L4 | [#3308](https://github.com/JustVugg/colibri/pull/3308) | [#31](https://github.com/CoTi1938/colibri/pull/31) |
| 14 | inkling2: select prompt experts on the device on L4 | [#3309](https://github.com/JustVugg/colibri/pull/3309) | [#32](https://github.com/CoTi1938/colibri/pull/32) |
| 15 | inkling2: group rows from multiple windows by expert on L4 | [#3310](https://github.com/JustVugg/colibri/pull/3310) | [#33](https://github.com/CoTi1938/colibri/pull/33) |
| 16 | inkling2: keep the state needed to resume a conversation on the device on L4 | [#3311](https://github.com/JustVugg/colibri/pull/3311) | [#34](https://github.com/CoTi1938/colibri/pull/34) |
| 17 | inkling2: reuse quantized inputs during decode on L4 | [#3312](https://github.com/JustVugg/colibri/pull/3312) | [#35](https://github.com/CoTi1938/colibri/pull/35) |
| 18 | inkling2: fuse more operations in the decode step on L4 | [#3313](https://github.com/JustVugg/colibri/pull/3313) | [#36](https://github.com/CoTi1938/colibri/pull/36) |
| 19 | inkling2: capture and replay the dedicated decode step on L4 | [#3314](https://github.com/JustVugg/colibri/pull/3314) | [#37](https://github.com/CoTi1938/colibri/pull/37) |
| 20 | inkling2: read prompts with BF16 or FP16 attention and INT8 products on L4 | [#3315](https://github.com/JustVugg/colibri/pull/3315) | [#38](https://github.com/CoTi1938/colibri/pull/38) |
| Python | python: isolate tests from the host environment and avoid initializing Xet for a log message | [#3316](https://github.com/JustVugg/colibri/pull/3316) | [#39](https://github.com/CoTi1938/colibri/pull/39) |
