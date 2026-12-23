# Pull requests in integration order

[Results and correctness](README.md) · [NVIDIA test inventory](cuda-tests.md) · [Mac integration checks](integration.md)

The first branch starts at [`dev f041a45c`](https://github.com/JustVugg/colibri/commit/f041a45c30eb1e604d663dd8e9c6be352008e2eb). The fork uses `review/qwen38-cuda-base` for that snapshot. Each subsequent step adds one commit to its predecessor. The comparison links show only the changes in that step.

| Step | Change | Diff | Local checks |
|---:|---|---|---|
| 01 | build: keep serial and CUDA checks portable across toolchains | [`9735816e`](https://github.com/CoTi1938/colibri/compare/f041a45c30eb1e604d663dd8e9c6be352008e2eb...9735816eea4d7b1c6f78a14d76a2f84f712fe722) | [Output](host/01.txt) |
| 02 | ggml: round the scalar tail the same way for one row and two | [`d6f4bcdd`](https://github.com/CoTi1938/colibri/compare/9735816eea4d7b1c6f78a14d76a2f84f712fe722...d6f4bcdd6ed54dc24721a20df261005ed479190c) | [Output](host/02.txt) |
| 03 | glm53: keep expert sums in the same order after a prefix restore | [`0e043589`](https://github.com/CoTi1938/colibri/compare/d6f4bcdd6ed54dc24721a20df261005ed479190c...0e043589a86b02180bbe4462cc161b33b8beba90) | [Output](host/03.txt) |
| 04 | qwen38: reuse BPE results for repeated pieces of the same input | [`8e83e1aa`](https://github.com/CoTi1938/colibri/compare/0e043589a86b02180bbe4462cc161b33b8beba90...8e83e1aafcf61584d6db4a64c790840eedbc9a53) | [Output](host/04.txt) |
| 05 | qwen38: keep partial INT4 rows intact on upload and during shared decode | [`a5eb676d`](https://github.com/CoTi1938/colibri/compare/8e83e1aafcf61584d6db4a64c790840eedbc9a53...a5eb676d6ab733f35e0cf029efab3a655a2686ef) | [Output](host/05.txt) |
| 06 | qwen38: read embedding rows through a shared mapping and pack IQ4_NL losslessly | [`22d9c3c1`](https://github.com/CoTi1938/colibri/compare/a5eb676d6ab733f35e0cf029efab3a655a2686ef...22d9c3c1d1b1e3bd1d8f06fe337d59e8f25ee549) | [Output](host/06.txt) |
| 07 | qwen38: budget CUDA expert slots for the actual GGUF projection formats | [`b9da4ee7`](https://github.com/CoTi1938/colibri/compare/22d9c3c1d1b1e3bd1d8f06fe337d59e8f25ee549...b9da4ee7a8385f441b16c5dfdc3e821b8f840871) | [Output](host/07.txt) |
| 08 | cuda: share GGUF block decoding across Qwen3.8 dense projections | [`248e3962`](https://github.com/CoTi1938/colibri/compare/b9da4ee7a8385f441b16c5dfdc3e821b8f840871...248e3962be0d8ef283797067a778e178fd3b79d3) | [Output](host/08.txt) |
| 09 | cuda: group prompt rows by expert and reuse staged weights in Qwen3.8 | [`50d2274d`](https://github.com/CoTi1938/colibri/compare/248e3962be0d8ef283797067a778e178fd3b79d3...50d2274d31c6b89f7b4535681782ad0ae6025fd4) | [Output](host/09.txt) |
| 10 | cuda: track in-flight expert copies and the buffers they use | [`6d2c8fd6`](https://github.com/CoTi1938/colibri/compare/50d2274d31c6b89f7b4535681782ad0ae6025fd4...6d2c8fd65219217747ffc5392e3fd11b174c7932) | [Output](host/10.txt) |
| 11 | cuda: keep selected keys and DeltaNet sums in order across Qwen3.8 schedules | [`36a0bab2`](https://github.com/CoTi1938/colibri/compare/6d2c8fd65219217747ffc5392e3fd11b174c7932...36a0bab25e6d42e0490cf3daebf28b94c31f9afa) | [Output](host/11.txt) |
| 12 | cuda: expose the Qwen3.8 router, fused operations and graph calls to the chain | [`0ffd7ce6`](https://github.com/CoTi1938/colibri/compare/36a0bab25e6d42e0490cf3daebf28b94c31f9afa...0ffd7ce6f708fde834d8b432616bd2ba066ffc40) | [Output](host/12.txt) |
| 13 | qwen38: read the gate and up matrices at their own GGUF strides | [`9e07f16f`](https://github.com/CoTi1938/colibri/compare/0ffd7ce6f708fde834d8b432616bd2ba066ffc40...9e07f16fa51670c7cb2ae7bac27bb73594e1a458) | [Output](host/13.txt) |
| 14 | qwen38: prepare Flash layer state and seed expert placement on CUDA | [`70080739`](https://github.com/CoTi1938/colibri/compare/9e07f16fa51670c7cb2ae7bac27bb73594e1a458...70080739cacbd35fcfb91b7f25f9c6c50bb9c05d) | [Output](host/14.txt) |
| 15 | qwen38: share staged experts across prompt chunks in Flash prefill | [`b47326fe`](https://github.com/CoTi1938/colibri/compare/70080739cacbd35fcfb91b7f25f9c6c50bb9c05d...b47326fe40de74d0ce7ad0db089d06c602458d80) | [Output](host/15.txt) |
| 16 | qwen38: run Flash-Next GGUF on the single-conversation CUDA schedule | [`d92d4e3e`](https://github.com/CoTi1938/colibri/compare/b47326fe40de74d0ce7ad0db089d06c602458d80...d92d4e3ebd4c8cf409d4f670a5564d39106b5883) | [Output](host/16.txt) |
| 17 | qwen38: resume pinned prompts at complete CUDA chunk boundaries | [`67940b74`](https://github.com/CoTi1938/colibri/compare/d92d4e3ebd4c8cf409d4f670a5564d39106b5883...67940b7443c3e4a3259898d98560c2a909c20343) | [Output](host/17.txt) |
| 18 | qwen38: verify lookup drafts against committed conversation history | [`cb5f4246`](https://github.com/CoTi1938/colibri/compare/67940b7443c3e4a3259898d98560c2a909c20343...cb5f424698d27c0c03ec44d1785a3ec97a896c90) | [Output](host/18.txt) |
| 19 | qwen38: measure prefill, time to first text and decode as a prompt grows | [`44ebddef`](https://github.com/CoTi1938/colibri/compare/cb5f424698d27c0c03ec44d1785a3ec97a896c90...44ebddefab2b7fa627d4b34605f89a64ba41f376) | [Output](host/19.txt) |
| 20 | qwen38: add reset, teacher-forced scoring and replay to profiling requests | [`e707263e`](https://github.com/CoTi1938/colibri/compare/44ebddefab2b7fa627d4b34605f89a64ba41f376...e707263e813d4aa5718d87b86b7923b524b8eee7) | [Output](host/20.txt) |
