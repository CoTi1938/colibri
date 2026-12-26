# CUDA and host checks · Inkling-2 Mini on L4

[Results](base.md) · [Correctness](correctness.txt) · [Review checks](review-checks.md)

The two CUDA builds are dev `cb5af03cc` and the full L4 branch `5245d3f9e`. These are cumulative checks. Links to individual cases in the PRs point into these logs.

| CUDA executable | Dev | Full branch |
|---|---|---|
| `test_cuda_inkc` | [368 passed, 2 failed](cuda/inkling-dev.txt) | [964 passed, 2 failed](cuda/inkling-kernels.txt) |
| `test_cuda_chain` | [Passed](cuda/chain-dev.txt) | [Passed](cuda/chain-trial.txt) |
| `test_cuda_bd` | No paired log here | [Passed](cuda/block-formats.txt) |

### Two FP8 reference exceptions

Both Inkling unit runs exited with status 1. The cases at S=100, K=2304 and S=1024, K=3072 exceed the tolerance against the CPU double reference. The errors were 2.94e-03 and 3.60e-03 respectively. [Failure details](cuda/inkling-known-failures.txt) · [Recorded status](cuda/test-cuda.json).

In a separate direct check, input and weight hashes matched, as did all 2,776,832 FP32 outputs for the five projections. See [dimensions and hashes](cuda/f8mm.csv). This comparison does not clear the original unit failures.

### Which path ran

The [startup lines](cuda/inkling-dispatch.txt) show shared arithmetic, FP8 K/V and grouped prompt with shared decode. All 75 branch process logs, including warm-up, contain those markers. None selected the legacy GGUF arithmetic. [Per-process log hashes](cuda/dispatch.csv). These markers identify the selected path. They do not measure each kernel or the optional legacy features separately.

### CPU and oracle

The measured branch passed eight targeted Linux host programs and sanitizer checks. On macOS, `make check` passed on the measured branch with 4,268 Python tests and 798 skipped. The synthetic GLM oracle matched 32/32 teacher-forced positions and 20/20 greedy tokens. That CPU oracle is independent of the full Inkling logits compared on the L4.
