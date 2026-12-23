# RTX PRO 6000 Blackwell Server Edition · CUDA tests

[Evidence index](README.md) · [FP32 comparisons](16-qwen38-flash/correctness.txt) · [Review checks](integration.md) · [Log hashes](cuda/logs.tsv)

The physical runs used Linux, CUDA 13.0.88, driver 595.112.07 and one SM 12.0 card. The measured source tree is `f9fcdb6742ae970d1b02389324976eeb0bc8dc57`. The [final check](cuda/receipt.txt) audited 286 required entries across 386 results. Three initial failures and their follow-ups are described below. Suites overlap.

### General backend

All 18 executables in `cuda-test` completed. Each link opens the corresponding launch in the [runtime log](cuda/test-cuda-final.txt). Some tests use numerical tolerances. An allocation failure printed by a negative test is expected.

1. [`backend_cuda_test`](cuda/test-cuda-final.txt#L3)
1. [`gemv_sk_part_test`](cuda/test-cuda-final.txt#L13)
1. [`expert_group_rows_test`](cuda/test-cuda-final.txt#L23)
1. [`cuda_init_failure_test`](cuda/test-cuda-final.txt#L51)
1. [`ragged_attention_test`](cuda/test-cuda-final.txt#L89)
1. [`vision_attention_test`](cuda/test-cuda-final.txt#L95)
1. [`vision_blocks_test`](cuda/test-cuda-final.txt#L110)
1. [`cuda_fmt_trap_test`](cuda/test-cuda-final.txt#L128)
1. [`bf16_cuda_test`](cuda/test-cuda-final.txt#L175)
1. [`fp8_warp_test`](cuda/test-cuda-final.txt#L191)
1. [`fp8_tc_test`](cuda/test-cuda-final.txt#L213)
1. [`absorb_determinism_test`](cuda/test-cuda-final.txt#L237)
1. [`fp8_cuda_test`](cuda/test-cuda-final.txt#L245)
1. [`weights_owned_test`](cuda/test-cuda-final.txt#L262)
1. [`mxfp4_cuda_test`](cuda/test-cuda-final.txt#L307)
1. [`mxfp4_expert_cuda_test`](cuda/test-cuda-final.txt#L338)
1. [`mxfp4_group_cuda_test`](cuda/test-cuda-final.txt#L349)
1. [`alloc_footprint_test`](cuda/test-cuda-final.txt#L365)

### CUDA chain

The [chain log](cuda/test-chain-study.txt) records 1,153 checks across six suites. The [per-check table](cuda/chain.tsv) preserves the test name and line number for each result.

| Executable | Checks |
|---|---:|
| [`cuda_chain_test`](cuda/test-chain-study.txt#L3) | 434 |
| [`cuda_dsv4c_test`](cuda/test-chain-study.txt#L491) | 89 |
| [`cuda_glm53c_test`](cuda/test-chain-study.txt#L605) | 219 |
| [`cuda_k3c_test`](cuda/test-chain-study.txt#L836) | 9 |
| [`cuda_hy4c_test`](cuda/test-chain-study.txt#L854) | 32 |
| [`cuda_inkc_test`](cuda/test-chain-study.txt#L903) | 370 |

[DFlash](cuda/dflash-full.txt) passed separately. The `qwen38-cuda-chain-check` target uses a simulated card on the host. The six programs above ran on the physical card.

### Focused checks

| Area | What ran | Evidence |
|---|---|---|
| Products | 106 batch shapes compared bit for bit. Other checks in the log include tolerance bounds. | [Block decoder](cuda/test-bd-new.txt#L464-L470) |
| Router | 40 cases per setting with `COLI_CUDA_Q38_WARP_ROUTE` | [Off](cuda/route-new-0.txt) · [On](cuda/route-new-1.txt) |
| Staging | Slot collisions, recycled pointers, spill addresses and graph state | [Warp planner](cuda/test-warp-new.txt) |
| INT4 serving | `qwen38-cuda-int4-serve-check` on two builds, then eight configurations on the retained fixture | [First build](cuda/serve-int4-direct.txt) · [Second build](cuda/serve-int4-target.txt) · [Eight configurations](cuda/repro-current.txt) |
| Concurrent requests | Replies compared with single-request runs | [BF16](cuda/mux-new-bf16.txt) · [FP8](cuda/mux-new-fp8.txt) · [Control](cuda/extra-control.txt) |
| Configuration | GPU visible, GPU hidden and CPU-only executable | [Visible](cuda/gpu-env-present.txt) · [Hidden](cuda/gpu-env-hidden.txt) · [CPU](cuda/gpu-env-cpu.txt) · [Strict mode](cuda/strict-controls.txt) |
| Sharded K/V | Refusal in a CUDA build and with host sanitizers | [Normal](cuda/kvb-regular.txt) · [Sanitized](cuda/kvb-sanitized.txt) |
| History | 48 checks of per-expert counts with prompt history unset, disabled and enabled | [Each case](cuda/history.tsv) · [Totals](cuda/history-join.txt) |
| IQ1_M | General FP16, Flash FP16, KV8 and KV4. Two independent runs of 64, 512 and 8,192 inputs with 128 decisions each | [Results](cuda/numerics.txt) · [Digests](cuda/replicas.json) |

For each IQ1_M configuration, all 384 vectors and choices matched across the two repetitions and the production binary reproduced all three replies. This measures repeatability within each configuration. The [matrix](16-qwen38-flash/method.md) compares engines.

### Host checks on the measured tree

The Linux checks covered 17 Qwen3.8 Make targets, [84 targeted Python tests](cuda/q38-all-python.txt) and the [GLM-5.3 tests](cuda/gl-cluster.txt), including [prefix checks across eight builds](cuda/gl-confirm.txt). Each of the GCC 14, GCC 15 and ASan + UBSan configurations ran 309 invocations of 305 distinct C programs. [Selected CPU results](cuda/cpu-excerpts.txt) include the row tails and embedding codecs. The broader Python suite reported 3,487 passes and 654 skips, including 31 class-level skips. Separate tests covered 346 of the skips. The other 308 remain outside coverage.

### Initial failures and follow-ups

1. `history-confirm` ran before one log arrived. Recombining the existing results gave [48 of 48](cuda/history-join.txt).
2. `same-paths` expected direct gathering to be on. On the measured tree the default matches explicit `0`. With `1` the 8,192-token request first differed at vector 1 and ID 28. [Attention control](cuda/attention-raw.txt).
3. `repro-int4` looked for an old fixture path. After checking the retained copies by hash, all [eight combinations](cuda/repro-current.txt) passed.

The excerpts replace local paths and omit fixture text. [Original and displayed log digests](cuda/logs.tsv) distinguish the source from the published excerpt. No Windows, AMD or other physical NVIDIA card was exercised here.
