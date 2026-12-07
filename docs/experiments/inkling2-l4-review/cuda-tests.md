# NVIDIA L4 — what actually ran

[Evidence index](README.md) · [Exact comparison](19-inkling-exact/correctness.txt) · [Reduced precision and CUPTI](20-inkling-flash-imma/correctness.txt) · [Qwen A3B](qwen36-a3b/correctness.txt)

### General CUDA backend: 17 executables completed

Full historical candidate `75024ed1`. `make -C c -j4 cuda-test CUDA=1 CUDA_ARCH=native`. All 17 ran successfully on physical hardware. Original full log SHA-256: `a6dd86a9170268d1bdb4044f3c80169f0bf3546e9eaa106ac24847336f4fa398`.

1. `backend_cuda_test`
2. `gemv_sk_part_test`
3. `expert_group_rows_test`
4. `cuda_init_failure_test`
5. `ragged_attention_test`
6. `vision_attention_test`
7. `cuda_fmt_trap_test`
8. `bf16_cuda_test`
9. `fp8_warp_test`
10. `fp8_tc_test`
11. `absorb_determinism_test`
12. `fp8_cuda_test`
13. `weights_owned_test`
14. `mxfp4_cuda_test`
15. `mxfp4_expert_cuda_test`
16. `mxfp4_group_cuda_test`
17. `alloc_footprint_test`

### Inkling CUDA kernels

`make -C c -j4 cuda-inkc-check CUDA=1 CUDA_ARCH=sm_89` on `75024ed1`: **886 ok lines, no FAIL, all passed**. [Runtime output for every reported case](cuda/inkling-kernels.txt). Includes attention, convolutions, mix and normalization, routing and expert products, weight round trips, ring-cache and graph behavior, tolerance and deterministic-repeat comparisons. The capture test deliberately discards work and checks the device stays usable. In the 75 full-branch runs with both approximate options off, capture/replay was observed with no spontaneous declines. **Functional results passed; the warning-free compilation gates did not.**

### Five earlier PR revisions — separate L4 session, base `4ef6dc7c`

`test_cuda_bd` was built and run independently on each of these tips. These are not test runs on the published PR SHAs.

| PR | Tested tip | Additional coverage | Evidence |
|---|---|---|---|
| 09 | `626a4327` | NVFP4 representations and products; concurrent streams | [rc 0](cuda/bd09.txt) |
| 13 | `57340013` | Grouped vs individual experts (Q8_0 and NVFP4) | [rc 0](cuda/bd13.txt) |
| 14 | `abca8109` | Prompt router: expected counts and expert output | [rc 0](cuda/bd14.txt) |
| 15 | `a1cc0416` | Expert ranks, ties and router scratch layouts | [rc 0](cuda/bd15.txt) |
| 17 | `001a446a` | Single-row projections, inputs and selected experts | [rc 0](cuda/bd17.txt) |

### State, vision, oracle and limits

- Parking: the continuation after a short intervening request matched the uninterrupted control; the device log recorded 24 K/V rows for a 2,049-token conversation. No low-memory fallback was observed.
- Loading the vision tower without image input matched the text control in 17/17 cases. The separate image-then-text scenario failed on dev and candidate (exit −6). The CUDA vision-attention unit test passing does not fix that server failure.
- Isolated P5: CUPTI observed 48 FP16 prefill launches before and 48 after; 128 output vectors identical. See the PR 20 correctness report for the measured revisions.
- Separate CPU oracle on the Linux host: 32/32 teacher-forced positions, 20/20 greedy tokens and 17 regression tests passed. This is not a GPU oracle.
- Full candidate `make check` on Linux failed: 11 Python failures and 15 errors. The independent Python fix passed the complete check on the same machine; it does not retroactively change the historical result.
- No new GPU run after rebasing on `34321d36`. Local CUDA syntax checks are not executions on a card; the simulated DLL matrix is not a native Windows run.
