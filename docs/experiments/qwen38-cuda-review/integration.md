# Review checks on macOS arm64

[Evidence index](README.md) · [Commit map](pull-requests.md) · [Command inventory](host/commands.tsv) · [Revision identities](integration.json)

Each of the 20 steps adds one commit to its predecessor. The series starts at `f041a45c30eb1e604d663dd8e9c6be352008e2eb` and ends at `e707263e813d4aa5718d87b86b7923b524b8eee7`. Applying all 20 patches in order gives tree `419ba2b63e067e8145852da54ddcdc7a718453ec`. Reversing them restores the starting tree.

The measured tree `f9fcdb6742ae970d1b02389324976eeb0bc8dc57` predates this integration. Replaying the work on the frozen matrix reference and resolving the overlap in `c/coli_env.h` reconstructs the measured tree. Integrating it with the review base reconstructs the final review tree. Of the 87 changed paths, 78 have the same blobs and file modes as the measured tree. The [other nine](integration.json) include changes from dev. No new 605-case GPU run was made on the review series.

The Mac ran 263 commands, with targeted tests, environment checks, dry runs of Make rules and Clang syntax checks. The C tests used small synthetic fixtures where required. The chain test simulates CUDA. Eight steps also checked the symbols referenced by the host-only CUDA chain object against the backend object. All referenced Colibri symbols were present.

Apple Clang 21 parsed host and SM 89 device code with CUDA 12.9 headers on the path without cuBLASLt. These were compiler checks. CUDA execution and Linux results are recorded [separately](cuda-tests.md).

| Step | Revision | Commands | Host symbols checked | Output |
|---:|---|---:|---:|---|
| 01 | `9735816e` | 20 | 36 | [Checks and output](host/01.txt) |
| 02 | `d6f4bcdd` | 7 | — | [Checks and output](host/02.txt) |
| 03 | `0e043589` | 7 | — | [Checks and output](host/03.txt) |
| 04 | `8e83e1aa` | 7 | — | [Checks and output](host/04.txt) |
| 05 | `a5eb676d` | 10 | — | [Checks and output](host/05.txt) |
| 06 | `22d9c3c1` | 8 | — | [Checks and output](host/06.txt) |
| 07 | `b9da4ee7` | 20 | 36 | [Checks and output](host/07.txt) |
| 08 | `248e3962` | 13 | 36 | [Checks and output](host/08.txt) |
| 09 | `50d2274d` | 17 | 36 | [Checks and output](host/09.txt) |
| 10 | `6d2c8fd6` | 13 | 41 | [Checks and output](host/10.txt) |
| 11 | `36a0bab2` | 13 | 44 | [Checks and output](host/11.txt) |
| 12 | `0ffd7ce6` | 19 | 60 | [Checks and output](host/12.txt) |
| 13 | `9e07f16f` | 10 | — | [Checks and output](host/13.txt) |
| 14 | `70080739` | 9 | — | [Checks and output](host/14.txt) |
| 15 | `b47326fe` | 8 | — | [Checks and output](host/15.txt) |
| 16 | `d92d4e3e` | 14 | — | [Checks and output](host/16.txt) |
| 17 | `67940b74` | 14 | — | [Checks and output](host/17.txt) |
| 18 | `cb5f4246` | 15 | — | [Checks and output](host/18.txt) |
| 19 | `44ebddef` | 8 | — | [Checks and output](host/19.txt) |
| 20 | `e707263e` | 31 | 60 | [Checks and output](host/20.txt) |

The reports include negative test messages and preserve skip and warning output. A zero exit can include skips. At step 1 the FP8 row test reported no AVX2. At step 12 Python reported five skips, including a class requiring a CUDA build. The prefix-store tests used `COLI_PREFIX_STORE_MB=64` because automatic sizing disabled the store on this low-memory Mac. The same 27 tests passed under that explicit cap on dev, step 17 and step 20. The harness reported unclosed file handles on all three.
