# RTX PRO 6000 Server — validation and limits

[Evidence index](README.md) · [End-to-end FP32 equality](correctness.txt) · [Timings](base.md)

## General CUDA backend: 18 executables passed

On the measured final source `5de5e9d6176b46bdf414982774c83da75725f555`, `make -C c cuda-test CUDA_ARCH=native` completed with exit **0** on a second physical RTX PRO 6000 Blackwell Server Edition. All 18 executables were invoked by the unmodified make target. No test needed a baseline rerun. [Executable list and original log hash](cuda/cuda-test.txt).

This was not a warning-free build: the compiler printed 300 warning occurrences (many repeat when the target recompiles the same CUDA sources). The `cuda-test` target does **not** run the separate Inkling kernel suite or establish end-to-end accuracy.

## Why there is a projection fallback

In a diagnostic 512-token probe on this SKU, the combined split-K temporary needed **52,690,944 bytes (50.25 MiB)** for five projections. The backend declined before launch (`−1`) at the 48 MiB workspace limit. The previous caller stopped the dedicated forward. The corrected caller tries the five projections on the same stream and keeps the inputs in their prepared FP16 form. A launch failure (`0`) is not a request to retry. Once one projection has been queued, a later refusal is not returned as a no-work decline.

In the original end-to-end comparison, the stage-19 binary with the benchmark-only card override matched pure dev on 14/17 cases. The failures were the 512 request in sequence, the following 64 request in that process, and cold 512. The 17/17 result for the final build is reported separately in [correctness.txt](correctness.txt).

First pre-sampling vector in the one-token diagnostic (not a speed measurement):

| Build or control | FP32 SHA-256 |
|---|---|
| Pure dev | `91450b91d71d2e04e61ff61180b814553be37bb8c52be6d311e9542013571445` |
| Pre-fix stage #3314 with the benchmark-only card override | `ea6946b9aa1d795c32f6aed9a515fc7da27a39a801d8d2c490269e3b53820215` |
| Same pre-fix binary, FP16 output-projection switch off (diagnostic only) | `91450b91d71d2e04e61ff61180b814553be37bb8c52be6d311e9542013571445` |
| Stage with the corrected fallback | `91450b91d71d2e04e61ff61180b814553be37bb8c52be6d311e9542013571445` |

The targeted CUDA regression compared all five outputs to standalone matrix products, for both shared and separate normalized inputs: **0/10 passed with the old dispatch, 10/10 with the corrected dispatch**. [Runtime records](cuda/inkling-dispatch.txt). The separate host ABI test covers unavailable or truncated operations, offsets and declines before vs after work is queued.

## Dedicated Inkling suite: known failures, not an all-kernels pass

In the earlier Server Edition bring-up, the `test_cuda_inkc` binary reported the **same 73 failing checks** on stage #3314 (`77054e0d`, benchmark-only card override) and the integrated projection-fix build (`1e0e377f`), before the request masks were added. The added 10-output regression passed on the fixed dispatch. [The 73 matching failure lines](cuda/inkling-known-failures.txt) include declined operations as well as mix/loop numerical differences. They were **not** shown to be failures on pure dev; the dedicated suite was not rerun on `5de5e9d6` or the review tip. They do not change the result of the separate official target or the byte comparison on the 17 real workloads.

Source logs (SHA-256):

- `cuda_inkc_before.log`: `bfb92d7230016446c4cda7722db77e8283f32d8147ffc713b4e185930133e34e`
- `cuda_inkc_test.log`: `bfb92d7230016446c4cda7722db77e8283f32d8147ffc713b4e185930133e34e`
- `kt-old-dispatch.log`: `42c478a3840a410a47c12504215262b773db97bc5af66e6584621d69b0a2677a`
- `kt-reg.log`: `494a00b76df0824f7b2dd6765cb739328643f818ff528bf9152664a92c0ed313`
