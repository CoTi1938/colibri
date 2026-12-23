# Qwen3.8 Flash · throughput on RTX PRO 6000 Blackwell Server Edition

[Evidence index](../README.md) · **[TTFT and total time](latency.md)** · **[Free RAM and VRAM](memory.md)** · [Prefill](prefill.md) · [Manifests and samples](manifests.md)

Across **10 completed pairs without weight reads**, the median change was **+54.32% reading** and **+72.47% generation**. Two runs per engine. The other 70 inputs are shown separately below.

All arrows run from **dev** `f041a45c` **→ Flash** `f9fcdb67`. Headers give VRAM + RAM in decimal GB. Workload lengths count input tokens.

### 8 + 96 GB · IQ1_M

| Workload | Read dev → Flash (tok/s) | Change | Generate dev → Flash (tok/s) | Change |
|---|---:|---:|---:|---:|
| [64 cold](samples/11.json) | 255.36 → 49.76 | −80.51% | 51.82 → 85.78 | +65.53% |
| [512 in sequence](samples/12.json) | 188.06 → 162.69 | −13.49% | 57.95 → 90.84 | +56.76% |
| [64 final](samples/13.json) | 248.47 → 48.55 | −80.46% | 52.96 → 85.51 | +61.44% |
| [1,920](samples/14.json) | 516.44 → 2,893.84 | +460.34% | 52.37 → 97.50 | +86.18% |

### 12 + 96 GB · Q2_0

| Workload | Read dev → Flash (tok/s) | Change | Generate dev → Flash (tok/s) | Change |
|---|---:|---:|---:|---:|
| [64 cold](samples/31.json) | 375.14 → 522.96 | +39.41% | 65.12 → 121.61 | +86.74% |
| [512 in sequence](samples/32.json) | 1,032.78 → 1,747.79 | +69.23% | 70.22 → 117.99 | +68.04% |
| [1,920](samples/33.json) | 621.53 → 2,867.26 | +361.32% | 69.78 → 123.45 | +76.90% |

### 16 + 96 GB · Q2_0

| Workload | Read dev → Flash (tok/s) | Change | Generate dev → Flash (tok/s) | Change |
|---|---:|---:|---:|---:|
| [64 cold](samples/51.json) | 385.33 → 894.35 | +132.10% | 80.37 → 145.54 | +81.08% |
| [512 in sequence](samples/52.json) | 1,748.84 → 2,057.91 | +17.67% | 91.83 → 141.56 | +54.16% |
| [1,920](samples/53.json) | 1,070.32 → 3,285.75 | +206.99% | 78.41 → 143.47 | +82.96% |

## DISCO · 15 completed pairs with weight reads

During these short requests dev read weights from an ext4 volume backed by RAM. Flash had no measured reads. The last column gives the mean amount dev read per run. These figures do not measure an SSD. No relative gains are computed here.

On both third chat turns, Flash reused 1,024 input tokens and dev reused none. [Fresh-token prefill](prefill.md) accounts for that difference.

### 12 + 64 GB · IQ1_M

| Workload | Read dev → Flash (tok/s) | Generate dev → Flash (tok/s) | dev read (MiB) |
|---|---:|---:|---:|
| [Chat 1](samples/21.json) | 102.11 → 612.31 | 55.65 → 84.64 | 17.88 |
| [Chat 2](samples/22.json) | 467.09 → 2,214.82 | 66.74 → 96.08 | 34.41 |
| [Chat 3](samples/23.json) | 653.70 → 4,753.18 | 67.13 → 92.05 | 11.41 |
| [1,920](samples/25.json) | 542.76 → 3,266.21 | 54.95 → 121.66 | 117.48 |

### 16 + 64 GB · Q2_0

| Workload | Read dev → Flash (tok/s) | Generate dev → Flash (tok/s) | dev read (MiB) |
|---|---:|---:|---:|
| [64 cold](samples/41.json) | 427.29 → 652.00 | 80.71 → 129.15 | 6.57 |
| [512 in sequence](samples/42.json) | 1,695.56 → 2,354.59 | 91.87 → 119.71 | 33.82 |
| [64 final](samples/43.json) | 577.30 → 695.73 | 96.05 → 135.98 | 5.40 |
| [1,920](samples/44.json) | 1,071.68 → 3,481.38 | 79.65 → 130.27 | 117.20 |

### 24 + 64 GB · Q2_K_XL

| Workload | Read dev → Flash (tok/s) | Generate dev → Flash (tok/s) | dev read (MiB) |
|---|---:|---:|---:|
| [Chat 1](samples/61.json) | 296.62 → 723.19 | 59.40 → 94.07 | 17.87 |
| [Chat 2](samples/62.json) | 2,468.44 → 2,402.38 | 82.60 → 107.59 | 34.45 |
| [Chat 3](samples/63.json) | 2,891.34 → 5,265.58 | 82.47 → 100.46 | 12.21 |
| [1,920](samples/65.json) | 2,328.07 → 3,784.65 | 73.89 → 135.93 | 117.33 |

### 32 + 64 GB · IQ3_XXS

| Workload | Read dev → Flash (tok/s) | Generate dev → Flash (tok/s) | dev read (MiB) |
|---|---:|---:|---:|
| [64 cold](samples/71.json) | 392.11 → 1,005.83 | 89.08 → 152.92 | 6.77 |
| [512 in sequence](samples/72.json) | 1,211.60 → 3,333.36 | 97.38 → 151.61 | 32.85 |
| [1,920](samples/73.json) | 3,461.53 → 4,632.05 | 84.40 → 150.80 | 117.02 |

## Flash only · 55 inputs without a completed dev pair

The heading gives the reason dev has no timing. **DISCO** means the client stopped at a measured weight read. **TTFT stop** means dev passed the time to first text of the first Flash run, with no weight read observed. **No CUDA** means dev fell back to the CPU. The values in these tables are for Flash alone.

### 8 + 64 GB · IQ1_S · No CUDA

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [64 cold](samples/01.json) | 339.60 | 82.86 | 188.46 | 1,721.23 |
| [512 in sequence](samples/02.json) | 1,286.57 | 85.43 | 397.96 | 1,884.64 |
| [64 final](samples/03.json) | 344.49 | 85.58 | 185.78 | 1,669.72 |
| [512 cold](samples/04.json) | 1,287.27 | 83.03 | 397.74 | 1,927.36 |
| [1,920](samples/05.json) | 2,408.97 | 85.53 | 797.02 | 2,281.85 |
| [3,968](samples/06.json) | 3,152.53 | 81.31 | 1,258.67 | 2,820.55 |
| [8,064](samples/07.json) | 3,018.01 | 83.80 | 2,671.96 | 4,187.41 |
| [16,256](samples/08.json) | 2,855.49 | 85.73 | 5,692.89 | 7,174.33 |
| [32,640](samples/09.json) | 2,605.47 | 88.40 | 12,527.49 | 13,964.10 |
| [65,408 · KV4](samples/10.json) | 3,122.00 | 79.04 | 20,950.68 | 22,557.54 |

### 8 + 96 GB · IQ1_M · TTFT stop

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/15.json) | 4,013.30 | 95.34 | 988.71 | 2,320.81 |
| [8,064](samples/16.json) | 3,992.19 | 102.26 | 2,019.95 | 3,261.89 |
| [16,256](samples/17.json) | 3,981.31 | 96.21 | 4,083.12 | 5,403.16 |
| [32,640](samples/18.json) | 3,857.85 | 94.88 | 8,460.68 | 9,799.25 |
| [65,408](samples/19.json) | 3,658.96 | 94.12 | 17,876.14 | 19,225.55 |
| [130,944](samples/20.json) | 3,412.22 | 91.49 | 38,375.05 | 39,763.11 |

### 12 + 64 GB · IQ1_M · DISCO · stopped

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [Chat 4](samples/24.json) | 3,185.16 | 88.04 | 691.96 | 2,134.49 |
| [3,968](samples/26.json) | 6,518.69 | 118.86 | 608.71 | 1,677.16 |
| [8,064](samples/27.json) | 6,986.76 | 120.51 | 1,154.18 | 2,208.02 |
| [16,256](samples/28.json) | 5,521.82 | 114.75 | 2,943.96 | 4,050.75 |
| [32,640](samples/29.json) | 5,530.25 | 118.88 | 5,902.09 | 6,970.40 |
| [65,408](samples/30.json) | 3,571.42 | 111.06 | 18,314.29 | 19,457.81 |

### 12 + 96 GB · Q2_0 · TTFT stop

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/34.json) | 5,553.68 | 119.52 | 714.48 | 1,777.07 |
| [8,064](samples/35.json) | 8,304.50 | 112.72 | 971.04 | 2,097.71 |
| [16,256](samples/36.json) | 8,012.47 | 115.74 | 2,028.84 | 3,126.15 |
| [32,640](samples/37.json) | 6,464.80 | 113.79 | 5,048.88 | 6,164.97 |
| [65,408](samples/38.json) | 5,772.50 | 112.29 | 11,331.07 | 12,462.07 |
| [130,944](samples/39.json) | 5,582.83 | 101.63 | 23,454.78 | 24,704.44 |
| [262,016](samples/40.json) | 4,751.27 | 105.44 | 55,146.52 | 56,350.96 |

### 16 + 64 GB · Q2_0 · DISCO · stopped

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/45.json) | 6,194.36 | 125.92 | 640.59 | 1,649.17 |
| [8,064](samples/46.json) | 4,156.59 | 125.52 | 1,940.05 | 2,951.88 |
| [16,256](samples/47.json) | 3,994.83 | 128.16 | 4,069.26 | 5,060.19 |
| [32,640](samples/48.json) | 3,877.70 | 128.67 | 8,417.37 | 9,404.40 |
| [65,408](samples/49.json) | 3,192.22 | 123.91 | 20,489.82 | 21,514.78 |
| [98,176](samples/50.json) | 2,967.38 | 124.55 | 33,085.09 | 34,104.73 |

### 16 + 96 GB · Q2_0 · TTFT stop

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/54.json) | 6,214.93 | 141.54 | 638.46 | 1,535.74 |
| [8,064](samples/55.json) | 8,349.96 | 137.66 | 965.76 | 1,888.35 |
| [16,256](samples/56.json) | 8,030.04 | 143.41 | 2,024.40 | 2,909.96 |
| [32,640](samples/57.json) | 7,383.99 | 140.75 | 4,420.38 | 5,322.68 |
| [65,408](samples/58.json) | 6,086.47 | 134.08 | 10,753.08 | 11,700.30 |
| [130,944](samples/59.json) | 5,750.97 | 127.05 | 22,769.02 | 23,768.63 |
| [262,016](samples/60.json) | 4,953.72 | 125.79 | 52,892.73 | 53,902.34 |

### 24 + 64 GB · Q2_K_XL · DISCO · stopped

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [Chat 4](samples/64.json) | 3,457.37 | 108.12 | 637.48 | 1,812.11 |
| [3,968](samples/66.json) | 6,310.01 | 133.60 | 628.85 | 1,579.44 |
| [8,064](samples/67.json) | 4,231.81 | 132.24 | 1,905.57 | 2,865.93 |
| [16,256](samples/68.json) | 4,068.93 | 130.82 | 3,995.15 | 4,965.93 |
| [32,640](samples/69.json) | 3,917.03 | 131.59 | 8,332.85 | 9,298.01 |
| [65,408](samples/70.json) | 3,707.33 | 130.71 | 17,642.91 | 18,614.49 |

### 32 + 64 GB · IQ3_XXS · DISCO · stopped

| Workload | Read (tok/s) | Generate (tok/s) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/74.json) | 4,165.20 | 146.92 | 952.70 | 1,817.13 |
| [8,064](samples/75.json) | 4,146.36 | 147.57 | 1,944.97 | 2,805.60 |
| [16,256](samples/76.json) | 3,977.34 | 143.30 | 4,087.34 | 4,973.59 |
| [32,640](samples/77.json) | 3,757.22 | 146.85 | 8,687.62 | 9,552.45 |
| [65,408](samples/78.json) | 3,598.23 | 139.94 | 18,178.21 | 19,085.77 |
| [130,944](samples/79.json) | 3,330.32 | 138.47 | 39,319.87 | 40,237.03 |
| [196,480](samples/80.json) | 3,137.05 | 136.88 | 62,633.67 | 63,561.49 |

### How to read the numbers

One NVIDIA RTX PRO 6000 Blackwell Server Edition (SM 12.0, 97,887 MiB, driver 595.112.07), CUDA 13.0.88, GCC 14.3.0, Linux x86-64, 176 GiB host RAM and eight OpenMP threads. A separate process reserved excess VRAM. A cgroup capped host RAM with swap off. All eight budgets used the same physical machine. [Build identities](../integration.json) · [Weights](weights.json) · [Starting limits](starts.tsv).

Each of 18 groups ran in Flash, dev, dev, Flash order, with fresh processes and at least 30 seconds between runs. The warm-up used 64 input and 16 output tokens. The 64 cold, 512 in sequence and 64 final rows share a process when present. Cold means the first request after warm-up. Chat uses fixed turns with prefix reuse. The context curve leaves room for 128 generated tokens. For example, 1,920 input tokens use a 2K window. K/V is FP16 unless marked KV4.

Read is the complete input length divided by client time to first text. Generate is 127 divided by the seconds from the first to the last of 128 text events. Each rate is the median of two observations, equal to their mean. Change is `100 × (Flash / dev − 1)` using unrounded rates. Rates include slower cases. The [prefill report](prefill.md) separately covers new rows and engine timing. Run `python3 -B check_tables.py` from the [parent directory](../README.md) to recompute the displayed values.

Up to 2,048 input tokens the client allowed 30 seconds and 2 GiB of reads. For longer inputs the first weight read stopped either engine. Dev also had the TTFT cutoff above. Both process bytes and device sectors had to rise to count a read. Long requests selected by these limits cannot support an overall speedup estimate. Each engine has at most two measurements per input, below the three required by the project performance gate.

These measurements predate the review series ending at `e707263e`. The [integration record](../integration.md) identifies both trees.
