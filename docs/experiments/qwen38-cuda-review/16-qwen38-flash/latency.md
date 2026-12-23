# Qwen3.8 Flash · time to first text and total time

[Throughput](base.md) · [Free RAM and VRAM](memory.md) · [Prefill](prefill.md) · [Samples](manifests.md)

**dev → Flash** in milliseconds. Lower is faster. TTFT runs from the start of submission to the first text received. Total ends at `DONE`. Each value uses both completed runs. The headings show VRAM + RAM in GB.

## 10 pairs without weight reads

### 8 + 96 GB · IQ1_M

| Workload | TTFT dev → Flash (ms) | Change | Total dev → Flash (ms) | Change |
|---|---:|---:|---:|---:|
| [64 cold](samples/11.json) | 250.63 → 1,286.16 | +413.17% | 2,704.73 → 2,766.71 | +2.29% |
| [512 in sequence](samples/12.json) | 2,722.77 → 3,147.06 | +15.58% | 4,914.40 → 4,545.10 | −7.51% |
| [64 final](samples/13.json) | 257.59 → 1,318.20 | +411.74% | 2,655.63 → 2,803.47 | +5.57% |
| [1,920](samples/14.json) | 3,717.73 → 663.48 | −82.15% | 6,142.82 → 1,965.99 | −68.00% |

### 12 + 96 GB · Q2_0

| Workload | TTFT dev → Flash (ms) | Change | Total dev → Flash (ms) | Change |
|---|---:|---:|---:|---:|
| [64 cold](samples/31.json) | 170.61 → 122.38 | −28.27% | 2,120.84 → 1,166.72 | −44.99% |
| [512 in sequence](samples/32.json) | 495.77 → 292.94 | −40.91% | 2,304.49 → 1,369.27 | −40.58% |
| [1,920](samples/33.json) | 3,089.15 → 669.63 | −78.32% | 4,909.05 → 1,698.42 | −65.40% |

### 16 + 96 GB · Q2_0

| Workload | TTFT dev → Flash (ms) | Change | Total dev → Flash (ms) | Change |
|---|---:|---:|---:|---:|
| [64 cold](samples/51.json) | 168.13 → 71.56 | −57.44% | 1,749.61 → 944.18 | −46.03% |
| [512 in sequence](samples/52.json) | 292.92 → 248.80 | −15.06% | 1,676.00 → 1,145.95 | −31.63% |
| [1,920](samples/53.json) | 1,793.85 → 584.34 | −67.43% | 3,413.46 → 1,469.56 | −56.95% |

## DISCO · 15 pairs with reads from a RAM-backed volume

Both engines completed each request twice. Dev read weights during the request. The last column gives the mean per run.

### 12 + 64 GB · IQ1_M

| Workload | TTFT dev → Flash (ms) | Total dev → Flash (ms) | dev read (MiB) |
|---|---:|---:|---:|
| [Chat 1](samples/21.json) | 1,703.99 → 284.17 | 3,986.16 → 1,784.56 | 17.88 |
| [Chat 2](samples/22.json) | 3,380.51 → 712.93 | 5,283.29 → 2,034.81 | 34.41 |
| [Chat 3](samples/23.json) | 2,669.43 → 367.12 | 4,561.34 → 1,746.87 | 11.41 |
| [1,920](samples/25.json) | 3,537.49 → 587.84 | 5,848.94 → 1,631.73 | 117.48 |

### 16 + 64 GB · Q2_0

| Workload | TTFT dev → Flash (ms) | Total dev → Flash (ms) | dev read (MiB) |
|---|---:|---:|---:|
| [64 cold](samples/41.json) | 149.78 → 98.16 | 1,723.99 → 1,081.55 | 6.57 |
| [512 in sequence](samples/42.json) | 301.97 → 217.45 | 1,684.57 → 1,278.31 | 33.82 |
| [64 final](samples/43.json) | 110.90 → 91.99 | 1,433.14 → 1,025.93 | 5.40 |
| [1,920](samples/44.json) | 1,791.57 → 551.50 | 3,386.11 → 1,526.38 | 117.20 |

### 24 + 64 GB · Q2_K_XL

| Workload | TTFT dev → Flash (ms) | Total dev → Flash (ms) | dev read (MiB) |
|---|---:|---:|---:|
| [Chat 1](samples/61.json) | 599.49 → 240.60 | 2,737.85 → 1,590.60 | 17.87 |
| [Chat 2](samples/62.json) | 639.75 → 657.27 | 2,177.29 → 1,837.73 | 34.45 |
| [Chat 3](samples/63.json) | 603.53 → 331.40 | 2,143.49 → 1,595.54 | 12.21 |
| [1,920](samples/65.json) | 824.80 → 507.31 | 2,543.62 → 1,441.64 | 117.33 |

### 32 + 64 GB · IQ3_XXS

| Workload | TTFT dev → Flash (ms) | Total dev → Flash (ms) | dev read (MiB) |
|---|---:|---:|---:|
| [64 cold](samples/71.json) | 197.81 → 63.63 | 1,623.74 → 894.13 | 6.77 |
| [512 in sequence](samples/72.json) | 464.82 → 153.60 | 1,770.12 → 991.30 | 32.85 |
| [1,920](samples/73.json) | 554.67 → 414.51 | 2,059.53 → 1,256.70 | 117.02 |

## Flash only · 55 inputs

The heading records why dev has no completed pair. A TTFT stop alone does not establish a weight read. The two Flash measurements remain separate below.

### 8 + 64 GB · IQ1_S · No CUDA

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [64 cold](samples/01.json) | 188.48 | 188.44 | 188.46 | 1,721.23 |
| [512 in sequence](samples/02.json) | 398.00 | 397.91 | 397.96 | 1,884.64 |
| [64 final](samples/03.json) | 185.70 | 185.86 | 185.78 | 1,669.72 |
| [512 cold](samples/04.json) | 397.68 | 397.80 | 397.74 | 1,927.36 |
| [1,920](samples/05.json) | 797.85 | 796.19 | 797.02 | 2,281.85 |
| [3,968](samples/06.json) | 1,258.68 | 1,258.67 | 1,258.67 | 2,820.55 |
| [8,064](samples/07.json) | 2,672.95 | 2,670.97 | 2,671.96 | 4,187.41 |
| [16,256](samples/08.json) | 5,693.37 | 5,692.41 | 5,692.89 | 7,174.33 |
| [32,640](samples/09.json) | 12,520.89 | 12,534.08 | 12,527.49 | 13,964.10 |
| [65,408 · KV4](samples/10.json) | 20,941.81 | 20,959.55 | 20,950.68 | 22,557.54 |

### 8 + 96 GB · IQ1_M · TTFT stop

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/15.json) | 989.27 | 988.16 | 988.71 | 2,320.81 |
| [8,064](samples/16.json) | 2,019.72 | 2,020.18 | 2,019.95 | 3,261.89 |
| [16,256](samples/17.json) | 4,070.11 | 4,096.12 | 4,083.12 | 5,403.16 |
| [32,640](samples/18.json) | 8,452.20 | 8,469.17 | 8,460.68 | 9,799.25 |
| [65,408](samples/19.json) | 17,880.40 | 17,871.89 | 17,876.14 | 19,225.55 |
| [130,944](samples/20.json) | 38,386.41 | 38,363.69 | 38,375.05 | 39,763.11 |

### 12 + 64 GB · IQ1_M · DISCO · stopped

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [Chat 4](samples/24.json) | 691.76 | 692.15 | 691.96 | 2,134.49 |
| [3,968](samples/26.json) | 609.29 | 608.13 | 608.71 | 1,677.16 |
| [8,064](samples/27.json) | 1,153.16 | 1,155.20 | 1,154.18 | 2,208.02 |
| [16,256](samples/28.json) | 2,943.18 | 2,944.73 | 2,943.96 | 4,050.75 |
| [32,640](samples/29.json) | 5,901.36 | 5,902.82 | 5,902.09 | 6,970.40 |
| [65,408](samples/30.json) | 18,311.58 | 18,317.00 | 18,314.29 | 19,457.81 |

### 12 + 96 GB · Q2_0 · TTFT stop

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/34.json) | 715.50 | 713.47 | 714.48 | 1,777.07 |
| [8,064](samples/35.json) | 969.45 | 972.63 | 971.04 | 2,097.71 |
| [16,256](samples/36.json) | 2,032.35 | 2,025.34 | 2,028.84 | 3,126.15 |
| [32,640](samples/37.json) | 5,049.98 | 5,047.79 | 5,048.88 | 6,164.97 |
| [65,408](samples/38.json) | 11,296.45 | 11,365.69 | 11,331.07 | 12,462.07 |
| [130,944](samples/39.json) | 23,453.00 | 23,456.57 | 23,454.78 | 24,704.44 |
| [262,016](samples/40.json) | 55,143.88 | 55,149.15 | 55,146.52 | 56,350.96 |

### 16 + 64 GB · Q2_0 · DISCO · stopped

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/45.json) | 643.03 | 638.15 | 640.59 | 1,649.17 |
| [8,064](samples/46.json) | 1,940.43 | 1,939.68 | 1,940.05 | 2,951.88 |
| [16,256](samples/47.json) | 4,070.66 | 4,067.87 | 4,069.26 | 5,060.19 |
| [32,640](samples/48.json) | 8,418.84 | 8,415.90 | 8,417.37 | 9,404.40 |
| [65,408](samples/49.json) | 20,491.62 | 20,488.03 | 20,489.82 | 21,514.78 |
| [98,176](samples/50.json) | 33,084.03 | 33,086.15 | 33,085.09 | 34,104.73 |

### 16 + 96 GB · Q2_0 · TTFT stop

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/54.json) | 637.89 | 639.04 | 638.46 | 1,535.74 |
| [8,064](samples/55.json) | 967.65 | 963.86 | 965.76 | 1,888.35 |
| [16,256](samples/56.json) | 2,027.97 | 2,020.84 | 2,024.40 | 2,909.96 |
| [32,640](samples/57.json) | 4,422.31 | 4,418.44 | 4,420.38 | 5,322.68 |
| [65,408](samples/58.json) | 11,019.76 | 10,486.40 | 10,753.08 | 11,700.30 |
| [130,944](samples/59.json) | 22,768.74 | 22,769.31 | 22,769.02 | 23,768.63 |
| [262,016](samples/60.json) | 52,895.90 | 52,889.57 | 52,892.73 | 53,902.34 |

### 24 + 64 GB · Q2_K_XL · DISCO · stopped

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [Chat 4](samples/64.json) | 637.45 | 637.51 | 637.48 | 1,812.11 |
| [3,968](samples/66.json) | 630.30 | 627.39 | 628.85 | 1,579.44 |
| [8,064](samples/67.json) | 1,906.06 | 1,905.07 | 1,905.57 | 2,865.93 |
| [16,256](samples/68.json) | 3,995.26 | 3,995.05 | 3,995.15 | 4,965.93 |
| [32,640](samples/69.json) | 8,335.12 | 8,330.59 | 8,332.85 | 9,298.01 |
| [65,408](samples/70.json) | 17,624.06 | 17,661.75 | 17,642.91 | 18,614.49 |

### 32 + 64 GB · IQ3_XXS · DISCO · stopped

| Workload | TTFT 1 (ms) | TTFT 2 (ms) | TTFT (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| [3,968](samples/74.json) | 958.86 | 946.53 | 952.70 | 1,817.13 |
| [8,064](samples/75.json) | 1,960.84 | 1,929.10 | 1,944.97 | 2,805.60 |
| [16,256](samples/76.json) | 4,114.90 | 4,059.77 | 4,087.34 | 4,973.59 |
| [32,640](samples/77.json) | 8,743.21 | 8,632.04 | 8,687.62 | 9,552.45 |
| [65,408](samples/78.json) | 18,264.74 | 18,091.69 | 18,178.21 | 19,085.77 |
| [130,944](samples/79.json) | 39,528.99 | 39,110.75 | 39,319.87 | 40,237.03 |
| [196,480](samples/80.json) | 62,957.85 | 62,309.49 | 62,633.67 | 63,561.49 |
