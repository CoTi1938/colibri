# Qwen3.8 Flash · time to first text and decode on RTX PRO 6000 Blackwell Server Edition

[Evidence index](../README.md) · **[FP32 comparison and limits](correctness.txt)** · [Manifests and samples](manifests.md) · [Memory at peak use](memory.md)

**80 inputs on one card, under eight VRAM and RAM limits.** Flash completed each input twice. Both engines finished both runs on 25 inputs. Ten of those 25 had no observed weight reads. Fifteen read from a RAM-backed volume. The two engines produced the same text across all four runs on five inputs, including only [one without reads](samples/12.json).

The timed programs used `dev` at `f041a45c` and the full candidate tree `f9fcdb67` without the logit probe. Both received the same input frames, weights and memory limits. Each engine chose its own placements. The [605-case comparison](matrix.tsv) used a different reference and controlled settings. The review series ends at `e707263e` and has separate [integration checks](../integration.md).

### How to read the tables

Each arrow runs from **dev to Flash**. Figures are means of the two completed measurements for that engine. TTFT runs from the start of submission to the first text received. The prefill estimate divides new input tokens by the delay to the prefix log message. It includes setup and log delivery. Decode uses the 127 intervals between 128 text events. Total runs through `DONE`. A dash means there is no completed pair. The text column compares all four responses.

Short inputs could finish with reads. For longer inputs the client cancelled at the first weight read or, for dev, when the first Flash TTFT elapsed. These limits favour fast completions. A TTFT stop alone says nothing about storage. The records support workload-level inspection with two repetitions. The upstream performance gate requires at least three. No overall speedup is estimated.

| VRAM + RAM in GB | Weights | Completed twice on both | No reads | RAM volume | Read stop | TTFT stop | CUDA unavailable |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 + 64 | IQ1_S | 0 | 0 | 0 | 0 | 0 | 10 |
| 8 + 96 | IQ1_M | 4 | 4 | 0 | 0 | 6 | 0 |
| 12 + 64 | IQ1_M | 4 | 0 | 4 | 6 | 0 | 0 |
| 12 + 96 | Q2_0 | 3 | 3 | 0 | 0 | 7 | 0 |
| 16 + 64 | Q2_0 | 4 | 0 | 4 | 6 | 0 | 0 |
| 16 + 96 | Q2_0 | 3 | 3 | 0 | 0 | 7 | 0 |
| 24 + 64 | Q2_K_XL | 4 | 0 | 4 | 6 | 0 | 0 |
| 32 + 64 | IQ3_XXS | 3 | 0 | 3 | 7 | 0 | 0 |

### 8 + 64 GB · IQ1_S

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [64 first](samples/01.json) | 64 | — → 188.46 | — → 340.0 | — → 82.86 | — → 1,721.23 | CUDA unavailable | — |
| [512 in sequence](samples/02.json) | 512 | — → 397.96 | — → 1,287.5 | — → 85.43 | — → 1,884.64 | CUDA unavailable | — |
| [64 last](samples/03.json) | 64 | — → 185.78 | — → 344.9 | — → 85.58 | — → 1,669.72 | CUDA unavailable | — |
| [512 alone](samples/04.json) | 512 | — → 397.74 | — → 1,288.2 | — → 83.03 | — → 1,927.36 | CUDA unavailable | — |
| [2K](samples/05.json) | 1,920 | — → 797.02 | — → 2,409.9 | — → 85.53 | — → 2,281.85 | CUDA unavailable | — |
| [4K](samples/06.json) | 3,968 | — → 1,258.67 | — → 3,153.2 | — → 81.31 | — → 2,820.55 | CUDA unavailable | — |
| [8K](samples/07.json) | 8,064 | — → 2,671.96 | — → 3,018.2 | — → 83.80 | — → 4,187.41 | CUDA unavailable | — |
| [16K](samples/08.json) | 16,256 | — → 5,692.89 | — → 2,855.6 | — → 85.73 | — → 7,174.33 | CUDA unavailable | — |
| [32K](samples/09.json) | 32,640 | — → 12,527.49 | — → 2,605.5 | — → 88.40 | — → 13,964.10 | CUDA unavailable | — |
| [64K · KV4](samples/10.json) | 65,408 | — → 20,950.68 | — → 3,122.0 | — → 79.04 | — → 22,557.54 | CUDA unavailable | — |

### 8 + 96 GB · IQ1_M

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [64 first](samples/11.json) | 64 | 250.63 → 1,286.16 | 255.4 → 49.8 | 51.82 → 85.78 | 2,704.73 → 2,766.71 | complete | no |
| [512 in sequence](samples/12.json) | 512 | 2,722.77 → 3,147.06 | 188.1 → 162.7 | 57.95 → 90.84 | 4,914.40 → 4,545.10 | complete | yes |
| [64 last](samples/13.json) | 64 | 257.59 → 1,318.20 | 248.5 → 48.6 | 52.96 → 85.51 | 2,655.63 → 2,803.47 | complete | no |
| [2K](samples/14.json) | 1,920 | 3,717.73 → 663.48 | 516.5 → 2,894.7 | 52.37 → 97.50 | 6,142.82 → 1,965.99 | complete | no |
| [4K](samples/15.json) | 3,968 | — → 988.71 | — → 4,014.1 | — → 95.34 | — → 2,320.81 | TTFT stop | — |
| [8K](samples/16.json) | 8,064 | — → 2,019.95 | — → 3,992.5 | — → 102.26 | — → 3,261.89 | TTFT stop | — |
| [16K](samples/17.json) | 16,256 | — → 4,083.12 | — → 3,981.5 | — → 96.21 | — → 5,403.16 | TTFT stop | — |
| [32K](samples/18.json) | 32,640 | — → 8,460.68 | — → 3,857.9 | — → 94.88 | — → 9,799.25 | TTFT stop | — |
| [64K](samples/19.json) | 65,408 | — → 17,876.14 | — → 3,659.0 | — → 94.12 | — → 19,225.55 | TTFT stop | — |
| [128K](samples/20.json) | 130,944 | — → 38,375.05 | — → 3,412.2 | — → 91.49 | — → 39,763.11 | TTFT stop | — |

### 12 + 64 GB · IQ1_M

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [Chat 1](samples/21.json) | 174 | 1,703.99 → 284.17 | 102.1 → 613.0 | 55.65 → 84.64 | 3,986.16 → 1,784.56 | RAM volume | no |
| [Chat 2](samples/22.json) | 1,579 | 3,380.51 → 712.93 | 467.1 → 2,215.7 | 66.74 → 96.08 | 5,283.29 → 2,034.81 | RAM volume | yes |
| [Chat 3](samples/23.json) | 1,745 | 2,669.43 → 367.12 | 653.7 → 1,965.7 | 67.13 → 92.05 | 4,561.34 → 1,746.87 | RAM volume | yes |
| [Chat 4](samples/24.json) | 2,204 | — → 691.96 | — → 1,706.0 | — → 88.04 | — → 2,134.49 | read stop | — |
| [2K](samples/25.json) | 1,920 | 3,537.49 → 587.84 | 542.8 → 3,267.8 | 54.95 → 121.66 | 5,848.94 → 1,631.73 | RAM volume | no |
| [4K](samples/26.json) | 3,968 | — → 608.71 | — → 6,521.6 | — → 118.86 | — → 1,677.16 | read stop | — |
| [8K](samples/27.json) | 8,064 | — → 1,154.18 | — → 6,988.1 | — → 120.51 | — → 2,208.02 | read stop | — |
| [16K](samples/28.json) | 16,256 | — → 2,943.96 | — → 5,522.2 | — → 114.75 | — → 4,050.75 | read stop | — |
| [32K](samples/29.json) | 32,640 | — → 5,902.09 | — → 5,530.4 | — → 118.88 | — → 6,970.40 | read stop | — |
| [64K](samples/30.json) | 65,408 | — → 18,314.29 | — → 3,571.5 | — → 111.06 | — → 19,457.81 | read stop | — |

### 12 + 96 GB · Q2_0

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [64 first](samples/31.json) | 64 | 170.61 → 122.38 | 375.3 → 524.3 | 65.12 → 121.61 | 2,120.84 → 1,166.72 | complete | no |
| [512 in sequence](samples/32.json) | 512 | 495.77 → 292.94 | 1,032.9 → 1,749.8 | 70.22 → 117.99 | 2,304.49 → 1,369.27 | complete | no |
| [2K](samples/33.json) | 1,920 | 3,089.15 → 669.63 | 621.5 → 2,868.8 | 69.78 → 123.45 | 4,909.05 → 1,698.42 | complete | no |
| [4K](samples/34.json) | 3,968 | — → 714.48 | — → 5,556.2 | — → 119.52 | — → 1,777.07 | TTFT stop | — |
| [8K](samples/35.json) | 8,064 | — → 971.04 | — → 8,306.8 | — → 112.72 | — → 2,097.71 | TTFT stop | — |
| [16K](samples/36.json) | 16,256 | — → 2,028.84 | — → 8,013.3 | — → 115.74 | — → 3,126.15 | TTFT stop | — |
| [32K](samples/37.json) | 32,640 | — → 5,048.88 | — → 6,465.0 | — → 113.79 | — → 6,164.97 | TTFT stop | — |
| [64K](samples/38.json) | 65,408 | — → 11,331.07 | — → 5,772.6 | — → 112.29 | — → 12,462.07 | TTFT stop | — |
| [128K](samples/39.json) | 130,944 | — → 23,454.78 | — → 5,582.9 | — → 101.63 | — → 24,704.44 | TTFT stop | — |
| [256K](samples/40.json) | 262,016 | — → 55,146.52 | — → 4,751.3 | — → 105.44 | — → 56,350.96 | TTFT stop | — |

### 16 + 64 GB · Q2_0

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [64 first](samples/41.json) | 64 | 149.78 → 98.16 | 427.5 → 653.4 | 80.71 → 129.15 | 1,723.99 → 1,081.55 | RAM volume | no |
| [512 in sequence](samples/42.json) | 512 | 301.97 → 217.45 | 1,695.8 → 2,355.6 | 91.87 → 119.71 | 1,684.57 → 1,278.31 | RAM volume | no |
| [64 last](samples/43.json) | 64 | 110.90 → 91.99 | 577.6 → 696.4 | 96.05 → 135.98 | 1,433.14 → 1,025.93 | RAM volume | no |
| [2K](samples/44.json) | 1,920 | 1,791.57 → 551.50 | 1,071.7 → 3,483.3 | 79.65 → 130.27 | 3,386.11 → 1,526.38 | RAM volume | no |
| [4K](samples/45.json) | 3,968 | — → 640.59 | — → 6,197.2 | — → 125.92 | — → 1,649.17 | read stop | — |
| [8K](samples/46.json) | 8,064 | — → 1,940.05 | — → 4,157.1 | — → 125.52 | — → 2,951.88 | read stop | — |
| [16K](samples/47.json) | 16,256 | — → 4,069.26 | — → 3,995.0 | — → 128.16 | — → 5,060.19 | read stop | — |
| [32K](samples/48.json) | 32,640 | — → 8,417.37 | — → 3,877.8 | — → 128.67 | — → 9,404.40 | read stop | — |
| [64K](samples/49.json) | 65,408 | — → 20,489.82 | — → 3,192.2 | — → 123.91 | — → 21,514.78 | read stop | — |
| [96K](samples/50.json) | 98,176 | — → 33,085.09 | — → 2,967.4 | — → 124.55 | — → 34,104.73 | read stop | — |

### 16 + 96 GB · Q2_0

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [64 first](samples/51.json) | 64 | 168.13 → 71.56 | 385.4 → 902.4 | 80.37 → 145.54 | 1,749.61 → 944.18 | complete | no |
| [512 in sequence](samples/52.json) | 512 | 292.92 → 248.80 | 1,749.2 → 2,063.1 | 91.83 → 141.56 | 1,676.00 → 1,145.95 | complete | no |
| [2K](samples/53.json) | 1,920 | 1,793.85 → 584.34 | 1,070.4 → 3,289.4 | 78.41 → 143.47 | 3,413.46 → 1,469.56 | complete | no |
| [4K](samples/54.json) | 3,968 | — → 638.46 | — → 6,220.8 | — → 141.54 | — → 1,535.74 | TTFT stop | — |
| [8K](samples/55.json) | 8,064 | — → 965.76 | — → 8,354.8 | — → 137.66 | — → 1,888.35 | TTFT stop | — |
| [16K](samples/56.json) | 16,256 | — → 2,024.40 | — → 8,032.0 | — → 143.41 | — → 2,909.96 | TTFT stop | — |
| [32K](samples/57.json) | 32,640 | — → 4,420.38 | — → 7,384.7 | — → 140.75 | — → 5,322.68 | TTFT stop | — |
| [64K](samples/58.json) | 65,408 | — → 10,753.08 | — → 6,086.7 | — → 134.08 | — → 11,700.30 | TTFT stop | — |
| [128K](samples/59.json) | 130,944 | — → 22,769.02 | — → 5,751.1 | — → 127.05 | — → 23,768.63 | TTFT stop | — |
| [256K](samples/60.json) | 262,016 | — → 52,892.73 | — → 4,953.8 | — → 125.79 | — → 53,902.34 | TTFT stop | — |

### 24 + 64 GB · Q2_K_XL

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [Chat 1](samples/61.json) | 174 | 599.49 → 240.60 | 296.7 → 724.4 | 59.40 → 94.07 | 2,737.85 → 1,590.60 | RAM volume | no |
| [Chat 2](samples/62.json) | 1,579 | 639.75 → 657.27 | 2,468.8 → 2,403.6 | 82.60 → 107.59 | 2,177.29 → 1,837.73 | RAM volume | yes |
| [Chat 3](samples/63.json) | 1,745 | 603.53 → 331.40 | 2,891.8 → 2,178.1 | 82.47 → 100.46 | 2,143.49 → 1,595.54 | RAM volume | yes |
| [Chat 4](samples/64.json) | 2,204 | — → 637.48 | — → 1,852.0 | — → 108.12 | — → 1,812.11 | read stop | — |
| [2K](samples/65.json) | 1,920 | 824.80 → 507.31 | 2,328.5 → 3,785.8 | 73.89 → 135.93 | 2,543.62 → 1,441.64 | RAM volume | no |
| [4K](samples/66.json) | 3,968 | — → 628.85 | — → 6,311.4 | — → 133.60 | — → 1,579.44 | read stop | — |
| [8K](samples/67.json) | 8,064 | — → 1,905.57 | — → 4,232.1 | — → 132.24 | — → 2,865.93 | read stop | — |
| [16K](samples/68.json) | 16,256 | — → 3,995.15 | — → 4,069.0 | — → 130.82 | — → 4,965.93 | read stop | — |
| [32K](samples/69.json) | 32,640 | — → 8,332.85 | — → 3,917.1 | — → 131.59 | — → 9,298.01 | read stop | — |
| [64K](samples/70.json) | 65,408 | — → 17,642.91 | — → 3,707.4 | — → 130.71 | — → 18,614.49 | read stop | — |

### 32 + 64 GB · IQ3_XXS

| Workload | Input | TTFT ms | Prefill est. tok/s | Decode tok/s | Total ms | dev outcome | Same text |
|---|---:|---:|---:|---:|---:|---|---|
| [64 first](samples/71.json) | 64 | 197.81 → 63.63 | 392.2 → 1,007.1 | 89.08 → 152.92 | 1,623.74 → 894.13 | RAM volume | no |
| [512 in sequence](samples/72.json) | 512 | 464.82 → 153.60 | 1,211.8 → 3,335.2 | 97.38 → 151.61 | 1,770.12 → 991.30 | RAM volume | no |
| [2K](samples/73.json) | 1,920 | 554.67 → 414.51 | 3,462.2 → 4,633.8 | 84.40 → 150.80 | 2,059.53 → 1,256.70 | RAM volume | no |
| [4K](samples/74.json) | 3,968 | — → 952.70 | — → 4,165.8 | — → 146.92 | — → 1,817.13 | read stop | — |
| [8K](samples/75.json) | 8,064 | — → 1,944.97 | — → 4,146.6 | — → 147.57 | — → 2,805.60 | read stop | — |
| [16K](samples/76.json) | 16,256 | — → 4,087.34 | — → 3,977.4 | — → 143.30 | — → 4,973.59 | read stop | — |
| [32K](samples/77.json) | 32,640 | — → 8,687.62 | — → 3,757.3 | — → 146.85 | — → 9,552.45 | read stop | — |
| [64K](samples/78.json) | 65,408 | — → 18,178.21 | — → 3,598.3 | — → 139.94 | — → 19,085.77 | read stop | — |
| [128K](samples/79.json) | 130,944 | — → 39,319.87 | — → 3,330.3 | — → 138.47 | — → 40,237.03 | read stop | — |
| [192K](samples/80.json) | 196,480 | — → 62,633.67 | — → 3,137.1 | — → 136.88 | — → 63,561.49 | read stop | — |

### Machine and protocol

One NVIDIA RTX PRO 6000 Blackwell Server Edition (SM 12.0, 97,887 MiB, driver 595.112.07), CUDA 13.0.88, GCC 14.3.0 and Linux x86-64. The host had 176 GiB of RAM and the benchmark used eight OpenMP threads. A separate process held the excess VRAM. A cgroup limited RAM with swap disabled. The weight volume was ext4 on a loop device backed by tmpfs. Its read times cannot predict SSD performance. [Build identities](../integration.json) · [Model files and hashes](weights.json).

Each of 18 groups ran four times, in Flash, dev, dev, Flash order, with at least 30 seconds between runs. A process started with a 64-input, 16-output warm-up where CUDA was available. A stop could require a restart. The input labels on the context curve include the 128 positions reserved for generation. A 2K window takes 1,920 input tokens. Only 8 + 64 GB used KV4, for its last 64K point. All other timings used FP16 K/V.

Inputs through 2,048 tokens could run for up to 30 seconds and read up to 2 GiB. Above that size the client watched process bytes and weight-device sectors at 5 ms intervals and also checked at completion. Read stops required both counters to increase. Only dev had the extra TTFT threshold. All 20 TTFT stops had no observed reads. With IQ1_S at 8 + 64 GB, dev fell back to the CPU, leaving ten CUDA comparisons unavailable.

For [23 matching input frames](cross-check.tsv) the candidate also had a matrix result with the same weights and limits. It repeated every response in the 21 cases with the same prior requests. Workloads 40 and 60 used a different sequence and automatic K/V growth. Both responses differed from the controlled run. Requests 23 and 63 had different prefix reuse across engines. No logit vectors were collected while timing.
