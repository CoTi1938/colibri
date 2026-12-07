# Inkling-2 on L4 — results and correctness

**Ready for review against upstream `dev`; not an upstream release.** One physical NVIDIA L4. Start with the workload report for throughput, the correctness file for what matched (and what did not), or the manifests to inspect the four samples behind each median.

| What was measured | Results | Correctness | Recheck the numbers |
|---|---|---|---|
| Inkling-2 Mini · exact configuration | [17 workloads](19-inkling-exact/base.md) | [Checks and limits](19-inkling-exact/correctness.txt) | [Manifests & samples](19-inkling-exact/manifests.md) |
| Inkling-2 Mini · Flash + IMMA | [17 workloads](20-inkling-flash-imma/base.md) | [Checks and limits](20-inkling-flash-imma/correctness.txt) | [Manifests & samples](20-inkling-flash-imma/manifests.md) |
| Qwen3.6-35B-A3B · shared-code check | [17 workloads](qwen36-a3b/base.md) | [Checks and limits](qwen36-a3b/correctness.txt) | [Manifests & samples](qwen36-a3b/manifests.md) |

**Review the changes:** [PR 19 · exact stack and Qwen control](https://github.com/JustVugg/colibri/pull/3314) · [PR 20 · Flash and IMMA](https://github.com/JustVugg/colibri/pull/3315) · [Independent Python fix](https://github.com/JustVugg/colibri/pull/3316) · [All review PRs, in order](pull-requests.md).

**What changed?** The exact configuration matched the original dev on all 17 texts and 2,103 FP32 output vectors. Turning Flash and IMMA on together gave a **33% median prompt-throughput gain vs the same build with both off**, not vs dev. Outputs can change; there is no text-quality claim. On Qwen A3B, the full-branch control matched dev on 17 texts and 1,650 FP32 vectors.

**Dig deeper:** [NVIDIA CUDA suite, per-tip runs and known failures](cuda-tests.md) · [What was checked after rebasing](integration.md) · [Review pull requests](pull-requests.md).

The reports identify what was measured: dev `c8c28186`, full candidate `75024ed1`, the earlier tips for the five individual L4 runs and the two isolated P5 revisions. The code review stack (`3332e66a` on `34321d36`) is newer. Do not assign a historical GPU test or speedup to an unmeasured review tip.
