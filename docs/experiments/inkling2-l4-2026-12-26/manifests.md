# Inkling-2 Mini · experiment manifests

[Results](base.md) · [Correctness](correctness.txt) · [Representative 16K reading manifest](manifest.json)

Each of the 17 workloads has a reading and a generation manifest. The two manifests reference the same sample file by relative path and SHA-256. A is dev `cb5af03cc` and B is the cumulative branch `5245d3f9e`. Round 0 is the discarded warm-up. Rounds 1 to 4 are the retained observations per arm.

| Workload | Manifests | Timings |
|---|---|---|
| 64 cold | [Read](manifests/00-read_tok_s.json) · [Generate](manifests/00-gen_tok_s.json) | [4 runs per arm](samples/00.json) |
| 512 in sequence | [Read](manifests/01-read_tok_s.json) · [Generate](manifests/01-gen_tok_s.json) | [4 runs per arm](samples/01.json) |
| 64 final | [Read](manifests/02-read_tok_s.json) · [Generate](manifests/02-gen_tok_s.json) | [4 runs per arm](samples/02.json) |
| 512 cold | [Read](manifests/03-read_tok_s.json) · [Generate](manifests/03-gen_tok_s.json) | [4 runs per arm](samples/03.json) |
| 2,048 | [Read](manifests/04-read_tok_s.json) · [Generate](manifests/04-gen_tok_s.json) | [4 runs per arm](samples/04.json) |
| 4,096 | [Read](manifests/05-read_tok_s.json) · [Generate](manifests/05-gen_tok_s.json) | [4 runs per arm](samples/05.json) |
| 8,192 | [Read](manifests/06-read_tok_s.json) · [Generate](manifests/06-gen_tok_s.json) | [4 runs per arm](samples/06.json) |
| 16,384 | [Read](manifests/07-read_tok_s.json) · [Generate](manifests/07-gen_tok_s.json) | [4 runs per arm](samples/07.json) |
| 32,768 | [Read](manifests/08-read_tok_s.json) · [Generate](manifests/08-gen_tok_s.json) | [4 runs per arm](samples/08.json) |
| Chat 1 | [Read](manifests/09-read_tok_s.json) · [Generate](manifests/09-gen_tok_s.json) | [4 runs per arm](samples/09.json) |
| Chat 2 | [Read](manifests/10-read_tok_s.json) · [Generate](manifests/10-gen_tok_s.json) | [4 runs per arm](samples/10.json) |
| Chat 3 | [Read](manifests/11-read_tok_s.json) · [Generate](manifests/11-gen_tok_s.json) | [4 runs per arm](samples/11.json) |
| Chat 4 | [Read](manifests/12-read_tok_s.json) · [Generate](manifests/12-gen_tok_s.json) | [4 runs per arm](samples/12.json) |
| Chat 5 | [Read](manifests/13-read_tok_s.json) · [Generate](manifests/13-gen_tok_s.json) | [4 runs per arm](samples/13.json) |
| Chat 6 | [Read](manifests/14-read_tok_s.json) · [Generate](manifests/14-gen_tok_s.json) | [4 runs per arm](samples/14.json) |
| Chat 7 | [Read](manifests/15-read_tok_s.json) · [Generate](manifests/15-gen_tok_s.json) | [4 runs per arm](samples/15.json) |
| Chat 8 | [Read](manifests/16-read_tok_s.json) · [Generate](manifests/16-gen_tok_s.json) | [4 runs per arm](samples/16.json) |

From the repository root, validate the 34 records with the project validator.

~~~sh
python3 c/experiment_manifest.py docs/experiments/inkling2-l4-2026-12-26/manifests/*.json
~~~

[Per-request checks](parity.csv) · [Per-vector hashes](per-token.csv) · [Automatic 32K comparison](automatic-32k.csv) · [FP8 products](cuda/f8mm.csv)
