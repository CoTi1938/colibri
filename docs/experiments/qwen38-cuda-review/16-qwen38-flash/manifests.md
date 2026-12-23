# Qwen3.8 Flash · experiment records and samples

[Throughput](base.md) · [TTFT](latency.md) · [Memory](memory.md) · [Index](manifest.json) · [Weight shards](weights.json) · [Starting limits](starts.tsv)

Each workload has two slots per engine in **Flash → dev → dev → Flash** order. The sample file includes stops and CUDA limits. The JSON uses A for Flash and B for dev. These two-run records are marked `validator_compatible=false`. The project requires at least three completed observations per engine.

Each record contains build and launch commands and the SHA-256 of the corresponding sample file. `$SNAP` is the model directory. `$RUN` is fresh per launch. Workload lengths give actual input tokens.

### 8 + 64 GB · IQ1_S

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| 64 cold | [Run 01](manifests/01.json) | [2/4 complete](samples/01.json) | No CUDA |
| 512 in sequence | [Run 02](manifests/02.json) | [2/4 complete](samples/02.json) | No CUDA |
| 64 final | [Run 03](manifests/03.json) | [2/4 complete](samples/03.json) | No CUDA |
| 512 cold | [Run 04](manifests/04.json) | [2/4 complete](samples/04.json) | No CUDA |
| 1,920 | [Run 05](manifests/05.json) | [2/4 complete](samples/05.json) | No CUDA |
| 3,968 | [Run 06](manifests/06.json) | [2/4 complete](samples/06.json) | No CUDA |
| 8,064 | [Run 07](manifests/07.json) | [2/4 complete](samples/07.json) | No CUDA |
| 16,256 | [Run 08](manifests/08.json) | [2/4 complete](samples/08.json) | No CUDA |
| 32,640 | [Run 09](manifests/09.json) | [2/4 complete](samples/09.json) | No CUDA |
| 65,408 · KV4 | [Run 10](manifests/10.json) | [2/4 complete](samples/10.json) | No CUDA |

### 8 + 96 GB · IQ1_M

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| 64 cold | [Run 11](manifests/11.json) | [4/4 complete](samples/11.json) | Complete |
| 512 in sequence | [Run 12](manifests/12.json) | [4/4 complete](samples/12.json) | Complete |
| 64 final | [Run 13](manifests/13.json) | [4/4 complete](samples/13.json) | Complete |
| 1,920 | [Run 14](manifests/14.json) | [4/4 complete](samples/14.json) | Complete |
| 3,968 | [Run 15](manifests/15.json) | [2/4 complete](samples/15.json) | TTFT stop |
| 8,064 | [Run 16](manifests/16.json) | [2/4 complete](samples/16.json) | TTFT stop |
| 16,256 | [Run 17](manifests/17.json) | [2/4 complete](samples/17.json) | TTFT stop |
| 32,640 | [Run 18](manifests/18.json) | [2/4 complete](samples/18.json) | TTFT stop |
| 65,408 | [Run 19](manifests/19.json) | [2/4 complete](samples/19.json) | TTFT stop |
| 130,944 | [Run 20](manifests/20.json) | [2/4 complete](samples/20.json) | TTFT stop |

### 12 + 64 GB · IQ1_M

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| Chat 1 · 174 | [Run 21](manifests/21.json) | [4/4 complete](samples/21.json) | DISCO · complete |
| Chat 2 · 1,579 | [Run 22](manifests/22.json) | [4/4 complete](samples/22.json) | DISCO · complete |
| Chat 3 · 1,745 | [Run 23](manifests/23.json) | [4/4 complete](samples/23.json) | DISCO · complete |
| Chat 4 · 2,204 | [Run 24](manifests/24.json) | [2/4 complete](samples/24.json) | DISCO · stopped |
| 1,920 | [Run 25](manifests/25.json) | [4/4 complete](samples/25.json) | DISCO · complete |
| 3,968 | [Run 26](manifests/26.json) | [2/4 complete](samples/26.json) | DISCO · stopped |
| 8,064 | [Run 27](manifests/27.json) | [2/4 complete](samples/27.json) | DISCO · stopped |
| 16,256 | [Run 28](manifests/28.json) | [2/4 complete](samples/28.json) | DISCO · stopped |
| 32,640 | [Run 29](manifests/29.json) | [2/4 complete](samples/29.json) | DISCO · stopped |
| 65,408 | [Run 30](manifests/30.json) | [2/4 complete](samples/30.json) | DISCO · stopped |

### 12 + 96 GB · Q2_0

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| 64 cold | [Run 31](manifests/31.json) | [4/4 complete](samples/31.json) | Complete |
| 512 in sequence | [Run 32](manifests/32.json) | [4/4 complete](samples/32.json) | Complete |
| 1,920 | [Run 33](manifests/33.json) | [4/4 complete](samples/33.json) | Complete |
| 3,968 | [Run 34](manifests/34.json) | [2/4 complete](samples/34.json) | TTFT stop |
| 8,064 | [Run 35](manifests/35.json) | [2/4 complete](samples/35.json) | TTFT stop |
| 16,256 | [Run 36](manifests/36.json) | [2/4 complete](samples/36.json) | TTFT stop |
| 32,640 | [Run 37](manifests/37.json) | [2/4 complete](samples/37.json) | TTFT stop |
| 65,408 | [Run 38](manifests/38.json) | [2/4 complete](samples/38.json) | TTFT stop |
| 130,944 | [Run 39](manifests/39.json) | [2/4 complete](samples/39.json) | TTFT stop |
| 262,016 | [Run 40](manifests/40.json) | [2/4 complete](samples/40.json) | TTFT stop |

### 16 + 64 GB · Q2_0

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| 64 cold | [Run 41](manifests/41.json) | [4/4 complete](samples/41.json) | DISCO · complete |
| 512 in sequence | [Run 42](manifests/42.json) | [4/4 complete](samples/42.json) | DISCO · complete |
| 64 final | [Run 43](manifests/43.json) | [4/4 complete](samples/43.json) | DISCO · complete |
| 1,920 | [Run 44](manifests/44.json) | [4/4 complete](samples/44.json) | DISCO · complete |
| 3,968 | [Run 45](manifests/45.json) | [2/4 complete](samples/45.json) | DISCO · stopped |
| 8,064 | [Run 46](manifests/46.json) | [2/4 complete](samples/46.json) | DISCO · stopped |
| 16,256 | [Run 47](manifests/47.json) | [2/4 complete](samples/47.json) | DISCO · stopped |
| 32,640 | [Run 48](manifests/48.json) | [2/4 complete](samples/48.json) | DISCO · stopped |
| 65,408 | [Run 49](manifests/49.json) | [2/4 complete](samples/49.json) | DISCO · stopped |
| 98,176 | [Run 50](manifests/50.json) | [2/4 complete](samples/50.json) | DISCO · stopped |

### 16 + 96 GB · Q2_0

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| 64 cold | [Run 51](manifests/51.json) | [4/4 complete](samples/51.json) | Complete |
| 512 in sequence | [Run 52](manifests/52.json) | [4/4 complete](samples/52.json) | Complete |
| 1,920 | [Run 53](manifests/53.json) | [4/4 complete](samples/53.json) | Complete |
| 3,968 | [Run 54](manifests/54.json) | [2/4 complete](samples/54.json) | TTFT stop |
| 8,064 | [Run 55](manifests/55.json) | [2/4 complete](samples/55.json) | TTFT stop |
| 16,256 | [Run 56](manifests/56.json) | [2/4 complete](samples/56.json) | TTFT stop |
| 32,640 | [Run 57](manifests/57.json) | [2/4 complete](samples/57.json) | TTFT stop |
| 65,408 | [Run 58](manifests/58.json) | [2/4 complete](samples/58.json) | TTFT stop |
| 130,944 | [Run 59](manifests/59.json) | [2/4 complete](samples/59.json) | TTFT stop |
| 262,016 | [Run 60](manifests/60.json) | [2/4 complete](samples/60.json) | TTFT stop |

### 24 + 64 GB · Q2_K_XL

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| Chat 1 · 174 | [Run 61](manifests/61.json) | [4/4 complete](samples/61.json) | DISCO · complete |
| Chat 2 · 1,579 | [Run 62](manifests/62.json) | [4/4 complete](samples/62.json) | DISCO · complete |
| Chat 3 · 1,745 | [Run 63](manifests/63.json) | [4/4 complete](samples/63.json) | DISCO · complete |
| Chat 4 · 2,204 | [Run 64](manifests/64.json) | [2/4 complete](samples/64.json) | DISCO · stopped |
| 1,920 | [Run 65](manifests/65.json) | [4/4 complete](samples/65.json) | DISCO · complete |
| 3,968 | [Run 66](manifests/66.json) | [2/4 complete](samples/66.json) | DISCO · stopped |
| 8,064 | [Run 67](manifests/67.json) | [2/4 complete](samples/67.json) | DISCO · stopped |
| 16,256 | [Run 68](manifests/68.json) | [2/4 complete](samples/68.json) | DISCO · stopped |
| 32,640 | [Run 69](manifests/69.json) | [2/4 complete](samples/69.json) | DISCO · stopped |
| 65,408 | [Run 70](manifests/70.json) | [2/4 complete](samples/70.json) | DISCO · stopped |

### 32 + 64 GB · IQ3_XXS

| Workload | Settings | Samples | dev outcome |
|---|---:|---:|---:|
| 64 cold | [Run 71](manifests/71.json) | [4/4 complete](samples/71.json) | DISCO · complete |
| 512 in sequence | [Run 72](manifests/72.json) | [4/4 complete](samples/72.json) | DISCO · complete |
| 1,920 | [Run 73](manifests/73.json) | [4/4 complete](samples/73.json) | DISCO · complete |
| 3,968 | [Run 74](manifests/74.json) | [2/4 complete](samples/74.json) | DISCO · stopped |
| 8,064 | [Run 75](manifests/75.json) | [2/4 complete](samples/75.json) | DISCO · stopped |
| 16,256 | [Run 76](manifests/76.json) | [2/4 complete](samples/76.json) | DISCO · stopped |
| 32,640 | [Run 77](manifests/77.json) | [2/4 complete](samples/77.json) | DISCO · stopped |
| 65,408 | [Run 78](manifests/78.json) | [2/4 complete](samples/78.json) | DISCO · stopped |
| 130,944 | [Run 79](manifests/79.json) | [2/4 complete](samples/79.json) | DISCO · stopped |
| 196,480 | [Run 80](manifests/80.json) | [2/4 complete](samples/80.json) | DISCO · stopped |

### Reading a sample

`events` contains the elapsed nanoseconds and byte count for each text fragment. `submit`, `returned`, `first_text`, `done` and the fields ending in `_ns` use monotonic nanoseconds when present. `ttft`, `total`, `prefill_log`, `prefill_engine_ms`, `stop_ms`, `wait_ms`, `max_gap`, `ram_at` and `vram_at` are milliseconds. `decode` and `prefill` are the external estimates in tokens per second. `engine_rate` and `prefill_engine` come from engine reports when available. `answer` is a response digest. `ram_free` and `vram_free` use decimal GB.

`MODEL_READ` and `TTFT` record separate stop causes. The historical status `DISCO` groups both. A cancelled call has no completed throughput, even when it produced some text. `LIMIT_CUDA` means no CUDA result. `prior_stop` records a break in the process history. Measurements publish counts, times and digests only.
