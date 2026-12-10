# Inkling-2 Mini · RTX PRO 6000 Blackwell Server Edition

Supporting evidence for the Server Edition port of the **exact** single-conversation CUDA stack. This is a follow-up to [#3314](https://github.com/JustVugg/colibri/pull/3314), not the reduced-precision path in [#3315](https://github.com/JustVugg/colibri/pull/3315).

| Question | Evidence |
|---|---|
| How did the complete profiled build compare with pure dev? | [All 17 workloads, absolute tok/s and deltas](base.md) |
| Did it preserve the reference output? | [Full FP32 and text comparison; per-workload hashes](correctness.txt) |
| What went into the medians? | [Per-metric manifests and retained samples](manifests.md) · [16K reading manifest](manifest.json) |
| Which phase selections were observed? | [Request policy and warm-up trace results](policy.md) |
| Why fall back at 512, and which CUDA tests passed or failed? | [General suite, projection regression and known failures](cuda-tests.md) |
| What was run on the review tree? | [Local integration checks](review-checks.md) |

### Measured and reviewed revisions

- **Measured on GPU:** pure dev [`3806eb15`](https://github.com/JustVugg/colibri/commit/3806eb15f0a1731064dcd08ed6d98bad053ace5b) vs [`5de5e9d6`](https://github.com/CoTi1938/colibri/commit/5de5e9d6176b46bdf414982774c83da75725f555). The latter includes the prerequisites through #3314, the FP16 fallback and the request policy; its `c/` tree is `d51d222d7fbf91381878e60bcb7691a47208c9df`. No benchmark-only GPU selector was used in this A/B. The private observer was present on both sides. The official `cuda-test` subsequently ran on the same candidate source without that observer.
- **Packaged for review:** the published #3314 tip (`ed6899be`) integrated with the measurement base reproduced the complete pre-port tree (`77054e0d`). The review branch also integrates upstream `dev` at `09168209`. The measured port patch applied to this integration base. Review-only changes sort the trace variable in the environment registry, extend the CPU selector tests and clarify documentation. [Only the port and its tests/docs](https://github.com/CoTi1938/colibri/compare/4cce6e69400099ca3a83525e92026fe63818350e...a3590e7477038bc30e0428e277d0c19a2553d963).
- The GPU timings, bit comparisons and CUDA test results belong to the measured SHAs, **not** to a new GPU run on the packaged review tip. They do not isolate the speed contribution of the port, the 512-token fallback or individual permission bits. No portability claim is made for Workstation/Max-Q editions, other checkpoints, Windows DLLs or other GPU families.
