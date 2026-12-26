# Inkling-2 Mini on NVIDIA L4 · 26 December 2026

[Results](base.md) · [Correctness](correctness.txt) · [Manifests and samples](manifests.md) · [CUDA tests](cuda-tests.md) · [Review checks](review-checks.md)

The [request on #3315](https://github.com/JustVugg/colibri/pull/3315#issuecomment-8055127878) asked for a comparison against dev after rebasing. This run covers the full single-slot path through [#3314](https://github.com/JustVugg/colibri/pull/3314), with shared arithmetic, on one physical L4. It excludes the Flash/IMMA option and the RTX PRO 6000 port.

The median changes across 17 workloads were **+143.17% for prompt reading** and **+4.53% for generation**. All 17 texts, 2,103 greedy token IDs and 420,721,974 FP32 logits matched bit for bit at temperature zero and equal chunk sizes.

The Inkling CUDA unit suite reported the same two FP8 exceptions on both builds against its CPU double reference. The [direct comparison](cuda/f8mm.csv) matched every FP32 output of those projections between builds.

The measured pair is `cb5af03cc` and `5245d3f9e`. The [review checks](review-checks.md) distinguish those measurements from the later commits and the local integration with #3596. No timing is attributed to an individual PR.
