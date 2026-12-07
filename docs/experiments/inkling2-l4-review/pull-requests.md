# Fork review — the PRs in integration order

[Results and correctness](README.md) · [NVIDIA test inventory](cuda-tests.md) · [Mac integration checks](integration.md)

Base `34321d36`. Each step compares only with its predecessor, not all previous contributions. The Python fix is independent. No PR in this review is submitted upstream.

| Step | Change | Review |
|---:|---|---|
| 01 | check-env: check environment variables in CUDA headers | [Compare](https://github.com/CoTi1938/colibri/compare/34321d36d7576fc1671522c0258d079704bef235...23a76703bd31ae0dda5df3af5189f0f60ab1e268) |
| 02 | tokenizer: index added tokens by first byte and reuse encodings for short pieces | [Compare](https://github.com/CoTi1938/colibri/compare/23a76703bd31ae0dda5df3af5189f0f60ab1e268...b15a49ffbaaa06ab164c1b1ca94dbec06233bf57) |
| 03 | qwen36: preload CUDA modules when the L4 profile is selected | [Compare](https://github.com/CoTi1938/colibri/compare/b15a49ffbaaa06ab164c1b1ca94dbec06233bf57...8f9d4d8e600740c948817b58ded890a201fa6133) |
| 04 | cuda: skip the current-device query when no card supports PDL | [Compare](https://github.com/CoTi1938/colibri/compare/8f9d4d8e600740c948817b58ded890a201fa6133...de923175684021af6f92977fa38c3a6ce9aa0336) |
| 05 | inkling2: prepare access to the dedicated path on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/de923175684021af6f92977fa38c3a6ce9aa0336...a65e816cf5b8892bf74fbf38d944f65f8a996733) |
| 06 | inkling2: prepare buffers and views for the dedicated path on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/a65e816cf5b8892bf74fbf38d944f65f8a996733...473cc5a59e1b2ee4ea407417428fc06ce8f2b7e9) |
| 07 | inkling2: bring state back to the host when needed on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/473cc5a59e1b2ee4ea407417428fc06ce8f2b7e9...b22aeefb566ffc7caf9a126f24d899acdde42bd7) |
| 08 | inkling2: parallelize the softcap and greedy token search on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/b22aeefb566ffc7caf9a126f24d899acdde42bd7...ab35b775520acf95eff9fc252e44630b397a01e8) |
| 09 | inkling2: reorder Q8_0 and NVFP4 weights on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/ab35b775520acf95eff9fc252e44630b397a01e8...9d4e73e3113b9dbe487d27d55c223604ab7e0910) |
| 10 | inkling2: compute prompt embeddings and projections on the device on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/9d4e73e3113b9dbe487d27d55c223604ab7e0910...0d41a62e16d4cd3a2bd5309598a2a664de3d7bc1) |
| 11 | inkling2: fuse prompt convolutions, normalizations and K/V writes on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/0d41a62e16d4cd3a2bd5309598a2a664de3d7bc1...d07b2bc9f341a7fa05a73aa32a1f80b49ae797b4) |
| 12 | inkling2: specialize prompt and decode attention on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/d07b2bc9f341a7fa05a73aa32a1f80b49ae797b4...dae388a1c5b8c6f4a2e52a39f39b5b753f805752) |
| 13 | inkling2: enable the dedicated single-conversation path on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/dae388a1c5b8c6f4a2e52a39f39b5b753f805752...48434b2abab8e7f23eb57196f691a969fb73c055) |
| 14 | inkling2: select prompt experts on the device on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/48434b2abab8e7f23eb57196f691a969fb73c055...bd5c1c545963bc1cb2e9ba4304758ac86a20cdfb) |
| 15 | inkling2: group rows from multiple windows by expert on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/bd5c1c545963bc1cb2e9ba4304758ac86a20cdfb...05177d465c12c26683e8b0384febfdbf29766dad) |
| 16 | inkling2: keep the state needed to resume a conversation on the device on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/05177d465c12c26683e8b0384febfdbf29766dad...ea03235a7f03839483790f77060fb7af6bf30fd3) |
| 17 | inkling2: reuse quantized inputs during decode on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/ea03235a7f03839483790f77060fb7af6bf30fd3...26bd328573658a53d8f8952a40ce54c5223088e8) |
| 18 | inkling2: fuse more operations in the decode step on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/26bd328573658a53d8f8952a40ce54c5223088e8...a98f102831e26f96d0d245892f35b1140a993078) |
| 19 | inkling2: capture and replay the dedicated decode step on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/a98f102831e26f96d0d245892f35b1140a993078...ed6899be2bfd9e6e1755117d3eca7cc367cf7593) |
| 20 | inkling2: read prompts with BF16 or FP16 attention and INT8 products on L4 | [Compare](https://github.com/CoTi1938/colibri/compare/ed6899be2bfd9e6e1755117d3eca7cc367cf7593...3332e66a84a54eab71f99a58be6ae390bab9a963) |
| Python | python: isolate tests from the host environment and avoid initializing Xet for a log message | [Compare](https://github.com/CoTi1938/colibri/compare/34321d36d7576fc1671522c0258d079704bef235...16ab18bd562961552388bb53d6888d4a9cb001f0) |
