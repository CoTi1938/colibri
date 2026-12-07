# Review stack — integration checks (Mac, no GPU)

Upstream base `34321d36d7576fc1671522c0258d079704bef235`; code tip `3332e66a84a54eab71f99a58be6ae390bab9a963`; 20 stacked changes, 23 commits. Compared with the pre-rebase series (`65cf4ba8`): 30 new upstream commits. Resolved overlapping lines in the Makefile, environment registry and reference guide; preserved the Hy4 and Inkling changes. All 23 deltas replay to their expected trees and all 23 environment-registry checks pass. The public CUDA table matches this upstream base field for field; the private v2 table header did not change in the rebase.

Built CPU Inkling; scanner, host syntax and targeted ABI, device-profile, window ownership and simulated Qwen chain tests passed. CUDA SM89 syntax of backend, chain and Hy4/Inkling/BD test sources was checked with Clang, **not run on a GPU**. The 25 host/provider pairs (dev, 05, 13, 19, 20) were exercised with stand-in libraries: only host 20 + provider 20 returned the private table. Not Windows on hardware.

Separate Python review branch: `16ab18bd562961552388bb53d6888d4a9cb001f0` on the same base; the three original diffs were reproduced byte for byte. Targeted Mac run: 236 tests, 65 skipped, no failures. The full Linux/macOS checks cited in its PR belong to `47671102`, not this repackaging. No Linux check was rerun for the rebase.
