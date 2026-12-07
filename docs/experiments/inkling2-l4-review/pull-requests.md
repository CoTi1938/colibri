# Fork review — the PRs in integration order

[Results and correctness](README.md) · [NVIDIA test inventory](cuda-tests.md) · [Mac integration checks](integration.md)

Base `34321d36`. Each step compares only with its predecessor, not all previous contributions. The Python fix is independent. No PR in this review is submitted upstream.

| Step | Change | Review |
|---:|---|---|
| 01 | check-env: check environment variables in CUDA headers | [#19](https://github.com/CoTi1938/colibri/pull/19) |
| 02 | tokenizer: index added tokens by first byte and reuse encodings for short pieces | [#20](https://github.com/CoTi1938/colibri/pull/20) |
| 03 | qwen36: preload CUDA modules when the L4 profile is selected | [#21](https://github.com/CoTi1938/colibri/pull/21) |
| 04 | cuda: skip the current-device query when no card supports PDL | [#22](https://github.com/CoTi1938/colibri/pull/22) |
| 05 | inkling2: prepare access to the dedicated path on L4 | [#23](https://github.com/CoTi1938/colibri/pull/23) |
| 06 | inkling2: prepare buffers and views for the dedicated path on L4 | [#24](https://github.com/CoTi1938/colibri/pull/24) |
| 07 | inkling2: bring state back to the host when needed on L4 | [#25](https://github.com/CoTi1938/colibri/pull/25) |
| 08 | inkling2: parallelize the softcap and greedy token search on L4 | [#26](https://github.com/CoTi1938/colibri/pull/26) |
| 09 | inkling2: reorder Q8_0 and NVFP4 weights on L4 | [#27](https://github.com/CoTi1938/colibri/pull/27) |
| 10 | inkling2: compute prompt embeddings and projections on the device on L4 | [#28](https://github.com/CoTi1938/colibri/pull/28) |
| 11 | inkling2: fuse prompt convolutions, normalizations and K/V writes on L4 | [#29](https://github.com/CoTi1938/colibri/pull/29) |
| 12 | inkling2: specialize prompt and decode attention on L4 | [#30](https://github.com/CoTi1938/colibri/pull/30) |
| 13 | inkling2: enable the dedicated single-conversation path on L4 | [#31](https://github.com/CoTi1938/colibri/pull/31) |
| 14 | inkling2: select prompt experts on the device on L4 | [#32](https://github.com/CoTi1938/colibri/pull/32) |
| 15 | inkling2: group rows from multiple windows by expert on L4 | [#33](https://github.com/CoTi1938/colibri/pull/33) |
| 16 | inkling2: keep the state needed to resume a conversation on the device on L4 | [#34](https://github.com/CoTi1938/colibri/pull/34) |
| 17 | inkling2: reuse quantized inputs during decode on L4 | [#35](https://github.com/CoTi1938/colibri/pull/35) |
| 18 | inkling2: fuse more operations in the decode step on L4 | [#36](https://github.com/CoTi1938/colibri/pull/36) |
| 19 | inkling2: capture and replay the dedicated decode step on L4 | [#37](https://github.com/CoTi1938/colibri/pull/37) |
| 20 | inkling2: read prompts with BF16 or FP16 attention and INT8 products on L4 | [#38](https://github.com/CoTi1938/colibri/pull/38) |
| Python | python: isolate tests from the host environment and avoid initializing Xet for a log message | [#39](https://github.com/CoTi1938/colibri/pull/39) |
