# What was checked on the packaged review source

[Evidence index](README.md) · [GPU evidence on the measured source](cuda-tests.md)

Review source `a3590e7477038bc30e0428e277d0c19a2553d963`, based on the published #3314 stack plus upstream `dev` `09168209`. Mac arm64, Apple clang 21.0.0, Python 3.12. The following are host checks, not a Linux GPU rerun:

- `env -u OMP_NUM_THREADS make -j4 check` **passed (exit 0)**. Its Python phase ran 3,876 tests, including 718 skips. The compiler emitted warnings; this is not a warning-free build. An earlier invocation inherited `OMP_NUM_THREADS=4` and failed three subcases that expected the CLI to pick six physical cores. The isolated test and the full suite passed with the override unset; no test was disabled.
- The compiled request selector matched all **204 phase decisions** (17 workloads × 6 blocks × 2 phases) in the expected policy. All **85 negative cases** kept the default permissions (neighbouring prompt sizes, reused prefixes, L4 and the broader PRO 6000 tag). A separate C test in the PR covers cold/warm 64 and 512 and out-of-profile requests.
- `tests/test_inkling2_cuda_profile`: **41 checks passed**. The private/public chain ABI test and the declined-projection fallback test passed. The Inkling window-view test passed its 18 ownership cases; the Qwen3.6 CUDA profile host test passed its 878 checks. The host Inkling kernel test skipped its x86-only lane case on this arm64 machine.
- `clang -DCOLI_CUDA -O2 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include -fsyntax-only c/inkling.c` passed (engine host translation unit only). This does not compile or run CUDA device code.
- The integration merges preserve both the raw/normalized tokenizer lists and the stacked first-byte index. `tests/test_tok_spm.c`: **38/38 encodes and 38/38 decodes** against its fixture, with the index on and with `COLI_TOK_FAST=0`.
- On the separate `glm_tiny` CPU fixture: **32/32 teacher-forced positions, 20/20 greedy tokens, 17/17 regression tests**. This oracle is not a measurement of Inkling perplexity.

Oracle commands, from `c/` with the generated fixture installed:

```sh
REF=ref_glm.json SNAP=./glm_tiny TF=1 COLI_TEMP=0 ORACLE_STRICT=1 ORACLE_TF_MAX_MISMATCHES=2 OMP_NUM_THREADS=4 ./colibri 64 16 16
REF=ref_glm.json SNAP=./glm_tiny COLI_TEMP=0 ORACLE_STRICT=1 OMP_NUM_THREADS=4 ./colibri 64 16 16
OMP_NUM_THREADS=4 python3 tests/test_glm_oracle.py
```
