# Qwen3.8 Flash · prefill of new prompt rows

[Throughput](base.md) · [TTFT and total time](latency.md) · [Samples](manifests.md)

**dev → Flash** in tokens per second. The estimate uses new tokens divided by the time from submission to the prefix log, including setup and log delivery. The last column uses the prefill timer inside Flash. Dev did not expose that timer. The [Read column](base.md) uses all input tokens and time to first text.

## 10 pairs without weight reads

### 8 + 96 GB · IQ1_M

| Workload | Fresh tokens | Est. dev → Flash | Change | Flash internal |
|---|---:|---:|---:|---:|
| [64 cold](samples/11.json) | 64 | 255.44 → 49.76 | −80.52% | 49.79 |
| [512 in sequence](samples/12.json) | 512 | 188.07 → 162.70 | −13.49% | 162.75 |
| [64 final](samples/13.json) | 64 | 248.54 → 48.55 | −80.46% | 48.58 |
| [1,920](samples/14.json) | 1,920 | 516.46 → 2,894.69 | +460.49% | 2,903.58 |

### 12 + 96 GB · Q2_0

| Workload | Fresh tokens | Est. dev → Flash | Change | Flash internal |
|---|---:|---:|---:|---:|
| [64 cold](samples/31.json) | 64 | 375.26 → 524.35 | +39.73% | 527.48 |
| [512 in sequence](samples/32.json) | 512 | 1,032.89 → 1,749.83 | +69.41% | 1,757.10 |
| [1,920](samples/33.json) | 1,920 | 621.55 → 2,868.78 | +361.56% | 2,878.20 |

### 16 + 96 GB · Q2_0

| Workload | Fresh tokens | Est. dev → Flash | Change | Flash internal |
|---|---:|---:|---:|---:|
| [64 cold](samples/51.json) | 64 | 385.44 → 902.38 | +134.12% | 915.51 |
| [512 in sequence](samples/52.json) | 512 | 1,749.23 → 2,063.12 | +17.94% | 2,075.87 |
| [1,920](samples/53.json) | 1,920 | 1,070.37 → 3,289.40 | +207.32% | 3,303.65 |

## DISCO · 15 pairs with reads from a RAM-backed volume

On each third chat turn Flash processes 721 fresh rows while dev processes 1,745. Both engines receive the full request.

### 12 + 64 GB · IQ1_M

| Workload | Fresh dev → Flash | Est. dev → Flash | Flash internal |
|---|---:|---:|---:|
| [Chat 1](samples/21.json) | 174 → 174 | 102.12 → 612.99 | 648.03 |
| [Chat 2](samples/22.json) | 1,579 → 1,579 | 467.10 → 2,215.65 | 2,251.01 |
| [Chat 3](samples/23.json) | 1,745 → 721 | 653.71 → 1,965.67 | 2,028.35 |
| [1,920](samples/25.json) | 1,920 → 1,920 | 542.77 → 3,267.82 | 3,277.79 |

### 16 + 64 GB · Q2_0

| Workload | Fresh dev → Flash | Est. dev → Flash | Flash internal |
|---|---:|---:|---:|
| [64 cold](samples/41.json) | 64 → 64 | 427.48 → 653.45 | 655.88 |
| [512 in sequence](samples/42.json) | 512 → 512 | 1,695.84 → 2,355.58 | 2,364.63 |
| [64 final](samples/43.json) | 64 → 64 | 577.59 → 696.39 | 699.16 |
| [1,920](samples/44.json) | 1,920 → 1,920 | 1,071.73 → 3,483.28 | 3,494.78 |

### 24 + 64 GB · Q2_K_XL

| Workload | Fresh dev → Flash | Est. dev → Flash | Flash internal |
|---|---:|---:|---:|
| [Chat 1](samples/61.json) | 174 → 174 | 296.66 → 724.43 | 772.97 |
| [Chat 2](samples/62.json) | 1,579 → 1,579 | 2,468.83 → 2,403.56 | 2,444.52 |
| [Chat 3](samples/63.json) | 1,745 → 721 | 2,891.75 → 2,178.14 | 2,254.53 |
| [1,920](samples/65.json) | 1,920 → 1,920 | 2,328.53 → 3,785.85 | 3,799.52 |

### 32 + 64 GB · IQ3_XXS

| Workload | Fresh dev → Flash | Est. dev → Flash | Flash internal |
|---|---:|---:|---:|
| [64 cold](samples/71.json) | 64 → 64 | 392.25 → 1,007.09 | 1,012.93 |
| [512 in sequence](samples/72.json) | 512 → 512 | 1,211.75 → 3,335.19 | 3,353.24 |
| [1,920](samples/73.json) | 1,920 → 1,920 | 3,462.18 → 4,633.81 | 4,655.74 |

## Flash only · 55 inputs

The heading gives the reason dev has no completed pair.

### 8 + 64 GB · IQ1_S · No CUDA

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [64 cold](samples/01.json) | 64 | 339.96 | 340.59 |
| [512 in sequence](samples/02.json) | 512 | 1,287.50 | 1,290.20 |
| [64 final](samples/03.json) | 64 | 344.86 | 345.53 |
| [512 cold](samples/04.json) | 512 | 1,288.21 | 1,291.06 |
| [1,920](samples/05.json) | 1,920 | 2,409.87 | 2,415.37 |
| [3,968](samples/06.json) | 3,968 | 3,153.17 | 3,160.49 |
| [8,064](samples/07.json) | 8,064 | 3,018.23 | 3,023.58 |
| [16,256](samples/08.json) | 16,256 | 2,855.59 | 2,859.30 |
| [32,640](samples/09.json) | 32,640 | 2,605.52 | 2,608.02 |
| [65,408 · KV4](samples/10.json) | 65,408 | 3,122.01 | 3,124.95 |

### 8 + 96 GB · IQ1_M · TTFT stop

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [3,968](samples/15.json) | 3,968 | 4,014.07 | 4,027.08 |
| [8,064](samples/16.json) | 8,064 | 3,992.47 | 4,002.49 |
| [16,256](samples/17.json) | 16,256 | 3,981.46 | 3,989.09 |
| [32,640](samples/18.json) | 32,640 | 3,857.93 | 3,863.57 |
| [65,408](samples/19.json) | 65,408 | 3,658.99 | 3,663.22 |
| [130,944](samples/20.json) | 130,944 | 3,412.23 | 3,415.35 |

### 12 + 64 GB · IQ1_M · DISCO · stopped

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [Chat 4](samples/24.json) | 1,180 | 1,705.98 | 1,735.58 |
| [3,968](samples/26.json) | 3,968 | 6,521.63 | 6,552.65 |
| [8,064](samples/27.json) | 8,064 | 6,988.08 | 7,017.04 |
| [16,256](samples/28.json) | 16,256 | 5,522.21 | 5,536.32 |
| [32,640](samples/29.json) | 32,640 | 5,530.44 | 5,541.70 |
| [65,408](samples/30.json) | 65,408 | 3,571.45 | 3,575.26 |

### 12 + 96 GB · Q2_0 · TTFT stop

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [3,968](samples/34.json) | 3,968 | 5,556.17 | 5,581.74 |
| [8,064](samples/35.json) | 8,064 | 8,306.78 | 8,349.61 |
| [16,256](samples/36.json) | 16,256 | 8,013.29 | 8,042.91 |
| [32,640](samples/37.json) | 32,640 | 6,465.04 | 6,480.38 |
| [65,408](samples/38.json) | 65,408 | 5,772.60 | 5,782.42 |
| [130,944](samples/39.json) | 130,944 | 5,582.87 | 5,590.58 |
| [262,016](samples/40.json) | 262,016 | 4,751.29 | 4,756.13 |

### 16 + 64 GB · Q2_0 · DISCO · stopped

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [3,968](samples/45.json) | 3,968 | 6,197.17 | 6,225.48 |
| [8,064](samples/46.json) | 8,064 | 4,157.12 | 4,167.31 |
| [16,256](samples/47.json) | 16,256 | 3,994.95 | 4,002.37 |
| [32,640](samples/48.json) | 32,640 | 3,877.76 | 3,883.36 |
| [65,408](samples/49.json) | 65,408 | 3,192.25 | 3,195.27 |
| [98,176](samples/50.json) | 98,176 | 2,967.40 | 2,969.84 |

### 16 + 96 GB · Q2_0 · TTFT stop

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [3,968](samples/54.json) | 3,968 | 6,220.75 | 6,256.46 |
| [8,064](samples/55.json) | 8,064 | 8,354.81 | 8,402.08 |
| [16,256](samples/56.json) | 16,256 | 8,032.05 | 8,064.03 |
| [32,640](samples/57.json) | 32,640 | 7,384.66 | 7,405.73 |
| [65,408](samples/58.json) | 65,408 | 6,086.68 | 6,098.22 |
| [130,944](samples/59.json) | 130,944 | 5,751.07 | 5,759.97 |
| [262,016](samples/60.json) | 262,016 | 4,953.76 | 4,959.57 |

### 24 + 64 GB · Q2_K_XL · DISCO · stopped

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [Chat 4](samples/64.json) | 1,180 | 1,851.98 | 1,886.28 |
| [3,968](samples/66.json) | 3,968 | 6,311.39 | 6,340.94 |
| [8,064](samples/67.json) | 8,064 | 4,232.06 | 4,242.79 |
| [16,256](samples/68.json) | 16,256 | 4,069.04 | 4,076.59 |
| [32,640](samples/69.json) | 32,640 | 3,917.08 | 3,922.77 |
| [65,408](samples/70.json) | 65,408 | 3,707.35 | 3,711.37 |

### 32 + 64 GB · IQ3_XXS · DISCO · stopped

| Workload | Fresh tokens | Flash estimate | Flash internal |
|---|---:|---:|---:|
| [3,968](samples/74.json) | 3,968 | 4,165.76 | 4,179.87 |
| [8,064](samples/75.json) | 8,064 | 4,146.58 | 4,157.78 |
| [16,256](samples/76.json) | 16,256 | 3,977.44 | 3,985.62 |
| [32,640](samples/77.json) | 32,640 | 3,757.27 | 3,762.98 |
| [65,408](samples/78.json) | 65,408 | 3,598.26 | 3,602.56 |
| [130,944](samples/79.json) | 130,944 | 3,330.33 | 3,333.50 |
| [196,480](samples/80.json) | 196,480 | 3,137.06 | 3,139.65 |
