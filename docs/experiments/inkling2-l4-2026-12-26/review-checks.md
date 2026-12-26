# Review checks after the L4 run

[Results](base.md) · [Correctness](correctness.txt) · [CUDA tests](cuda-tests.md)

| Stage | Base | Branch or tree | What was verified |
|---|---|---|---|
| L4 run | `cb5af03cc1748eef1f66e783d3ea0bb8d10f97e1` | `5245d3f9ee5d7c89f29c1121cce9d52ea2d1bb3a` | Prompt and decode timing, temperature-zero text and full logits on one physical L4 |
| Rebase after #3594 | `c254a3ae60fe5c00647997f83f53b45a31d7f23c` | `8e2ab3409b52cf513086896d3c475a2299db9e60` | Same native source files, headers and Make command lists for the standard binaries and probes |
| 18 review steps | `c254a3ae60fe5c00647997f83f53b45a31d7f23c` | `c4a21d0ec29947661c3c9c7c25a4490a3025e247` | Same native sources as the rebase, 28 commits, one stale tokenizer documentation line removed |
| Local integration with #3596 | `03b624904cb5fee54c144a1883ffcb97f62924ee` | Tree `1015b7e40af8e104af446a1d412265acc8a3ee51` | Local merge and rebase checks, CPU tests and Clang compilation |

Only the first row has measured L4 performance and logits. The first two builds stayed fixed when #3594 landed during round four. Their sets of 757 and 789 native files remained identical across that rebase.

The integrated code before the one-line documentation cleanup passed `make check` on macOS, with 4,335 Python tests and 798 skipped. The 28 review commits share the same `c/` trees as the corresponding control revisions. Across the series, the CPU builds passed 205 targeted C program runs. Each revision passed environment registration, PDL checks, the synthetic GLM oracle and Clang CUDA syntax checks. The macOS compiler reports unused variables in Inkling and Clang reports a libstdc++ deprecation in the CUDA test.

The #3596 update changed shared CUDA sources. All 18 merges and a temporary rebase of all 28 commits agreed on the resulting trees. The public table now has `device_named` at its end. The ABI checks passed at each commit, including a separate local test of the public tail and the private table. Both dev and the integrated stack passed 322 Qwen checks with a simulated CUDA provider. On the integrated stack, the 36 profile checks and the memory-view tests also passed with AddressSanitizer and UndefinedBehaviorSanitizer.

Clang 21 for SM 8.9 generated the same LLVM function bodies before and after #3596 for 2,406 dev functions and 2,876 branch functions. Source-location metadata changed. On both sides, six of the seven Linux host objects were byte-identical across the update. The changed object was `cuda_chain.cu`. These compiler checks do not establish the performance or logits of a new NVCC build. Testing on other GPU models remains open.

For integration, preserving the commits kept each incremental diff intact. In a separate simulation on the #3594 base, squashing #3300 first left the unchanged #3301 with three conflicts.
