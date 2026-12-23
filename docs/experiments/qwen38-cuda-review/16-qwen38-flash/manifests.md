# Qwen3.8 Flash · experiment records and samples

[Results](base.md) · [Correctness](correctness.txt) · [Manifest index](manifest.json) · [Model shard hashes](weights.json) · [Starting limits](starts.tsv)

The layout follows the Inkling review. These are **observational records**. Each workload has two slots per engine, including cancellations and unavailable CUDA paths. The project validator requires at least three positive samples per arm, a passing correctness gate and a single changed variable. Each record marks `validator_compatible` as false. No sample has been duplicated or borrowed from another run.

The timing logs use A for Flash and B for dev, in launch order **Flash → dev → dev → Flash**. The matrix files instead use A for the reference and B for the candidate. A workload record gives both builds and commands, the sha256 of its sample file, and the input order within the process. `$SNAP` is the model directory, `$RUN` is fresh per launch, and the two binary variables name the executables. The client submits the recorded frames over stdin. Input hashes identify the requests without publishing private text.

| ID | VRAM + RAM | Workload | Record | Timings | dev outcome |
|---:|---|---|---|---|---|
| 01 | 8 + 64 | 64 first | [Settings and metrics](manifests/01.json) | [4 slots](samples/01.json) | CUDA unavailable |
| 02 | 8 + 64 | 512 in sequence | [Settings and metrics](manifests/02.json) | [4 slots](samples/02.json) | CUDA unavailable |
| 03 | 8 + 64 | 64 last | [Settings and metrics](manifests/03.json) | [4 slots](samples/03.json) | CUDA unavailable |
| 04 | 8 + 64 | 512 alone | [Settings and metrics](manifests/04.json) | [4 slots](samples/04.json) | CUDA unavailable |
| 05 | 8 + 64 | 2K | [Settings and metrics](manifests/05.json) | [4 slots](samples/05.json) | CUDA unavailable |
| 06 | 8 + 64 | 4K | [Settings and metrics](manifests/06.json) | [4 slots](samples/06.json) | CUDA unavailable |
| 07 | 8 + 64 | 8K | [Settings and metrics](manifests/07.json) | [4 slots](samples/07.json) | CUDA unavailable |
| 08 | 8 + 64 | 16K | [Settings and metrics](manifests/08.json) | [4 slots](samples/08.json) | CUDA unavailable |
| 09 | 8 + 64 | 32K | [Settings and metrics](manifests/09.json) | [4 slots](samples/09.json) | CUDA unavailable |
| 10 | 8 + 64 | 64K · KV4 | [Settings and metrics](manifests/10.json) | [4 slots](samples/10.json) | CUDA unavailable |
| 11 | 8 + 96 | 64 first | [Settings and metrics](manifests/11.json) | [4 slots](samples/11.json) | complete |
| 12 | 8 + 96 | 512 in sequence | [Settings and metrics](manifests/12.json) | [4 slots](samples/12.json) | complete |
| 13 | 8 + 96 | 64 last | [Settings and metrics](manifests/13.json) | [4 slots](samples/13.json) | complete |
| 14 | 8 + 96 | 2K | [Settings and metrics](manifests/14.json) | [4 slots](samples/14.json) | complete |
| 15 | 8 + 96 | 4K | [Settings and metrics](manifests/15.json) | [4 slots](samples/15.json) | TTFT stop |
| 16 | 8 + 96 | 8K | [Settings and metrics](manifests/16.json) | [4 slots](samples/16.json) | TTFT stop |
| 17 | 8 + 96 | 16K | [Settings and metrics](manifests/17.json) | [4 slots](samples/17.json) | TTFT stop |
| 18 | 8 + 96 | 32K | [Settings and metrics](manifests/18.json) | [4 slots](samples/18.json) | TTFT stop |
| 19 | 8 + 96 | 64K | [Settings and metrics](manifests/19.json) | [4 slots](samples/19.json) | TTFT stop |
| 20 | 8 + 96 | 128K | [Settings and metrics](manifests/20.json) | [4 slots](samples/20.json) | TTFT stop |
| 21 | 12 + 64 | Chat 1 | [Settings and metrics](manifests/21.json) | [4 slots](samples/21.json) | RAM volume |
| 22 | 12 + 64 | Chat 2 | [Settings and metrics](manifests/22.json) | [4 slots](samples/22.json) | RAM volume |
| 23 | 12 + 64 | Chat 3 | [Settings and metrics](manifests/23.json) | [4 slots](samples/23.json) | RAM volume |
| 24 | 12 + 64 | Chat 4 | [Settings and metrics](manifests/24.json) | [4 slots](samples/24.json) | read stop |
| 25 | 12 + 64 | 2K | [Settings and metrics](manifests/25.json) | [4 slots](samples/25.json) | RAM volume |
| 26 | 12 + 64 | 4K | [Settings and metrics](manifests/26.json) | [4 slots](samples/26.json) | read stop |
| 27 | 12 + 64 | 8K | [Settings and metrics](manifests/27.json) | [4 slots](samples/27.json) | read stop |
| 28 | 12 + 64 | 16K | [Settings and metrics](manifests/28.json) | [4 slots](samples/28.json) | read stop |
| 29 | 12 + 64 | 32K | [Settings and metrics](manifests/29.json) | [4 slots](samples/29.json) | read stop |
| 30 | 12 + 64 | 64K | [Settings and metrics](manifests/30.json) | [4 slots](samples/30.json) | read stop |
| 31 | 12 + 96 | 64 first | [Settings and metrics](manifests/31.json) | [4 slots](samples/31.json) | complete |
| 32 | 12 + 96 | 512 in sequence | [Settings and metrics](manifests/32.json) | [4 slots](samples/32.json) | complete |
| 33 | 12 + 96 | 2K | [Settings and metrics](manifests/33.json) | [4 slots](samples/33.json) | complete |
| 34 | 12 + 96 | 4K | [Settings and metrics](manifests/34.json) | [4 slots](samples/34.json) | TTFT stop |
| 35 | 12 + 96 | 8K | [Settings and metrics](manifests/35.json) | [4 slots](samples/35.json) | TTFT stop |
| 36 | 12 + 96 | 16K | [Settings and metrics](manifests/36.json) | [4 slots](samples/36.json) | TTFT stop |
| 37 | 12 + 96 | 32K | [Settings and metrics](manifests/37.json) | [4 slots](samples/37.json) | TTFT stop |
| 38 | 12 + 96 | 64K | [Settings and metrics](manifests/38.json) | [4 slots](samples/38.json) | TTFT stop |
| 39 | 12 + 96 | 128K | [Settings and metrics](manifests/39.json) | [4 slots](samples/39.json) | TTFT stop |
| 40 | 12 + 96 | 256K | [Settings and metrics](manifests/40.json) | [4 slots](samples/40.json) | TTFT stop |
| 41 | 16 + 64 | 64 first | [Settings and metrics](manifests/41.json) | [4 slots](samples/41.json) | RAM volume |
| 42 | 16 + 64 | 512 in sequence | [Settings and metrics](manifests/42.json) | [4 slots](samples/42.json) | RAM volume |
| 43 | 16 + 64 | 64 last | [Settings and metrics](manifests/43.json) | [4 slots](samples/43.json) | RAM volume |
| 44 | 16 + 64 | 2K | [Settings and metrics](manifests/44.json) | [4 slots](samples/44.json) | RAM volume |
| 45 | 16 + 64 | 4K | [Settings and metrics](manifests/45.json) | [4 slots](samples/45.json) | read stop |
| 46 | 16 + 64 | 8K | [Settings and metrics](manifests/46.json) | [4 slots](samples/46.json) | read stop |
| 47 | 16 + 64 | 16K | [Settings and metrics](manifests/47.json) | [4 slots](samples/47.json) | read stop |
| 48 | 16 + 64 | 32K | [Settings and metrics](manifests/48.json) | [4 slots](samples/48.json) | read stop |
| 49 | 16 + 64 | 64K | [Settings and metrics](manifests/49.json) | [4 slots](samples/49.json) | read stop |
| 50 | 16 + 64 | 96K | [Settings and metrics](manifests/50.json) | [4 slots](samples/50.json) | read stop |
| 51 | 16 + 96 | 64 first | [Settings and metrics](manifests/51.json) | [4 slots](samples/51.json) | complete |
| 52 | 16 + 96 | 512 in sequence | [Settings and metrics](manifests/52.json) | [4 slots](samples/52.json) | complete |
| 53 | 16 + 96 | 2K | [Settings and metrics](manifests/53.json) | [4 slots](samples/53.json) | complete |
| 54 | 16 + 96 | 4K | [Settings and metrics](manifests/54.json) | [4 slots](samples/54.json) | TTFT stop |
| 55 | 16 + 96 | 8K | [Settings and metrics](manifests/55.json) | [4 slots](samples/55.json) | TTFT stop |
| 56 | 16 + 96 | 16K | [Settings and metrics](manifests/56.json) | [4 slots](samples/56.json) | TTFT stop |
| 57 | 16 + 96 | 32K | [Settings and metrics](manifests/57.json) | [4 slots](samples/57.json) | TTFT stop |
| 58 | 16 + 96 | 64K | [Settings and metrics](manifests/58.json) | [4 slots](samples/58.json) | TTFT stop |
| 59 | 16 + 96 | 128K | [Settings and metrics](manifests/59.json) | [4 slots](samples/59.json) | TTFT stop |
| 60 | 16 + 96 | 256K | [Settings and metrics](manifests/60.json) | [4 slots](samples/60.json) | TTFT stop |
| 61 | 24 + 64 | Chat 1 | [Settings and metrics](manifests/61.json) | [4 slots](samples/61.json) | RAM volume |
| 62 | 24 + 64 | Chat 2 | [Settings and metrics](manifests/62.json) | [4 slots](samples/62.json) | RAM volume |
| 63 | 24 + 64 | Chat 3 | [Settings and metrics](manifests/63.json) | [4 slots](samples/63.json) | RAM volume |
| 64 | 24 + 64 | Chat 4 | [Settings and metrics](manifests/64.json) | [4 slots](samples/64.json) | read stop |
| 65 | 24 + 64 | 2K | [Settings and metrics](manifests/65.json) | [4 slots](samples/65.json) | RAM volume |
| 66 | 24 + 64 | 4K | [Settings and metrics](manifests/66.json) | [4 slots](samples/66.json) | read stop |
| 67 | 24 + 64 | 8K | [Settings and metrics](manifests/67.json) | [4 slots](samples/67.json) | read stop |
| 68 | 24 + 64 | 16K | [Settings and metrics](manifests/68.json) | [4 slots](samples/68.json) | read stop |
| 69 | 24 + 64 | 32K | [Settings and metrics](manifests/69.json) | [4 slots](samples/69.json) | read stop |
| 70 | 24 + 64 | 64K | [Settings and metrics](manifests/70.json) | [4 slots](samples/70.json) | read stop |
| 71 | 32 + 64 | 64 first | [Settings and metrics](manifests/71.json) | [4 slots](samples/71.json) | RAM volume |
| 72 | 32 + 64 | 512 in sequence | [Settings and metrics](manifests/72.json) | [4 slots](samples/72.json) | RAM volume |
| 73 | 32 + 64 | 2K | [Settings and metrics](manifests/73.json) | [4 slots](samples/73.json) | RAM volume |
| 74 | 32 + 64 | 4K | [Settings and metrics](manifests/74.json) | [4 slots](samples/74.json) | read stop |
| 75 | 32 + 64 | 8K | [Settings and metrics](manifests/75.json) | [4 slots](samples/75.json) | read stop |
| 76 | 32 + 64 | 16K | [Settings and metrics](manifests/76.json) | [4 slots](samples/76.json) | read stop |
| 77 | 32 + 64 | 32K | [Settings and metrics](manifests/77.json) | [4 slots](samples/77.json) | read stop |
| 78 | 32 + 64 | 64K | [Settings and metrics](manifests/78.json) | [4 slots](samples/78.json) | read stop |
| 79 | 32 + 64 | 128K | [Settings and metrics](manifests/79.json) | [4 slots](samples/79.json) | read stop |
| 80 | 32 + 64 | 192K | [Settings and metrics](manifests/80.json) | [4 slots](samples/80.json) | read stop |

### Reading a sample

`events` contains the elapsed nanoseconds and byte count for each text fragment. `submit`, `returned`, `first_text`, `done` and the fields ending in `_ns` use monotonic nanoseconds when present. `ttft`, `total`, `prefill_log`, `prefill_engine_ms`, `stop_ms`, `wait_ms`, `max_gap`, `ram_at` and `vram_at` are milliseconds. `decode` and `prefill` are the external estimates in tokens per second. `engine_rate` and `prefill_engine` come from engine reports when available. `answer` is a response digest. `ram_free` and `vram_free` use decimal GB.

`MODEL_READ` and `TTFT` record separate stop causes. The historical status `DISCO` groups both. A cancelled call has no completed throughput, even when it produced some text. `LIMIT_CUDA` means no CUDA result. `prior_stop` records a break in the process history. Measurements publish counts, times and digests only.
