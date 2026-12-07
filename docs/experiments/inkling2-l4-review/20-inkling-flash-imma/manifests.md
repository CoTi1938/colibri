# Inkling-2 Mini · Flash + IMMA — experiment manifests

[Results](base.md) · [Correctness](correctness.txt) · [Representative manifest: 16K reading](manifest.json)

A = dev; B = full branch with Flash and IMMA off; C = the same branch with both on. A → C is the overall result with reduced precision; B → C isolates the pair, not either option.
[Direct dev → both-on figures](comparison-ac.json) are descriptive: both build and runtime configuration differ. No single-variable A/C manifest is claimed.


Each metric and workload has its own validator-compatible manifest. Public paths replace the original machine paths. SHA-256 identifies both the original manifest and the public sample evidence.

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
