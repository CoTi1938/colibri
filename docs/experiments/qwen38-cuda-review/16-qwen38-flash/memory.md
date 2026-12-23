# Qwen3.8 Flash · free memory at peak use

[Throughput](base.md) · [TTFT and total time](latency.md) · [Samples](manifests.md) · [Starting limits](starts.tsv)

**dev → Flash** in decimal GB. Δ is free memory on Flash minus free memory on dev. Each value is the lower of the two measured minima during completed requests. The headings give the VRAM + RAM limits.

## 10 pairs without weight reads

### 8 + 96 GB · IQ1_M

| Workload | Free RAM dev → Flash | Δ GB | Free VRAM dev → Flash | Δ GB |
|---|---:|---:|---:|---:|
| [64 cold](samples/11.json) | 26.691 → 27.097 | +0.406 | 0.380 → 0.453 | +0.073 |
| [512 in sequence](samples/12.json) | 26.658 → 27.095 | +0.437 | 0.338 → 0.413 | +0.075 |
| [64 final](samples/13.json) | 26.652 → 27.095 | +0.443 | 0.338 → 0.413 | +0.075 |
| [1,920](samples/14.json) | 26.553 → 27.100 | +0.547 | 0.158 → 0.319 | +0.161 |

### 12 + 96 GB · Q2_0

| Workload | Free RAM dev → Flash | Δ GB | Free VRAM dev → Flash | Δ GB |
|---|---:|---:|---:|---:|
| [64 cold](samples/31.json) | 24.136 → 28.589 | +4.453 | 0.913 → 0.510 | −0.403 |
| [512 in sequence](samples/32.json) | 24.045 → 28.578 | +4.533 | 0.684 → 0.470 | −0.214 |
| [1,920](samples/33.json) | 24.005 → 28.593 | +4.588 | 0.690 → 0.439 | −0.252 |

### 16 + 96 GB · Q2_0

| Workload | Free RAM dev → Flash | Δ GB | Free VRAM dev → Flash | Δ GB |
|---|---:|---:|---:|---:|
| [64 cold](samples/51.json) | 24.145 → 28.445 | +4.300 | 0.913 → 0.510 | −0.403 |
| [512 in sequence](samples/52.json) | 24.095 → 28.442 | +4.347 | 0.684 → 0.470 | −0.214 |
| [1,920](samples/53.json) | 24.009 → 28.530 | +4.521 | 0.690 → 0.439 | −0.252 |

## DISCO · 15 pairs with reads from a RAM-backed volume

The file cache counts towards the RAM cap. These values include its effect.

### 12 + 64 GB · IQ1_M

| Workload | Free RAM dev → Flash | Δ GB | Free VRAM dev → Flash | Δ GB |
|---|---:|---:|---:|---:|
| [Chat 1](samples/21.json) | 23.244 → 2.188 | −21.056 | 0.904 → 0.537 | −0.367 |
| [Chat 2](samples/22.json) | 22.981 → 2.060 | −20.921 | 0.724 → 0.466 | −0.258 |
| [Chat 3](samples/23.json) | 22.848 → 1.940 | −20.909 | 0.680 → 0.451 | −0.229 |
| [1,920](samples/25.json) | 23.266 → 2.420 | −20.845 | 1.946 → 0.451 | −1.495 |

### 16 + 64 GB · Q2_0

| Workload | Free RAM dev → Flash | Δ GB | Free VRAM dev → Flash | Δ GB |
|---|---:|---:|---:|---:|
| [64 cold](samples/41.json) | 20.967 → 2.422 | −18.545 | 0.913 → 0.552 | −0.361 |
| [512 in sequence](samples/42.json) | 20.863 → 2.412 | −18.451 | 0.684 → 0.512 | −0.172 |
| [64 final](samples/43.json) | 20.856 → 2.393 | −18.463 | 0.684 → 0.504 | −0.180 |
| [1,920](samples/44.json) | 20.697 → 2.353 | −18.344 | 0.690 → 0.481 | −0.210 |

### 24 + 64 GB · Q2_K_XL

| Workload | Free RAM dev → Flash | Δ GB | Free VRAM dev → Flash | Δ GB |
|---|---:|---:|---:|---:|
| [Chat 1](samples/61.json) | 11.551 → 2.181 | −9.369 | 0.854 → 0.514 | −0.340 |
| [Chat 2](samples/62.json) | 11.287 → 2.052 | −9.235 | 0.673 → 0.443 | −0.231 |
| [Chat 3](samples/63.json) | 11.155 → 1.932 | −9.223 | 0.663 → 0.428 | −0.235 |
| [1,920](samples/65.json) | 11.619 → 2.430 | −9.189 | 1.896 → 0.418 | −1.478 |

### 32 + 64 GB · IQ3_XXS

| Workload | Free RAM dev → Flash | Δ GB | Free VRAM dev → Flash | Δ GB |
|---|---:|---:|---:|---:|
| [64 cold](samples/71.json) | 7.830 → 2.443 | −5.386 | 0.764 → 0.529 | −0.235 |
| [512 in sequence](samples/72.json) | 7.764 → 2.433 | −5.331 | 0.722 → 0.489 | −0.233 |
| [1,920](samples/73.json) | 7.539 → 2.451 | −5.088 | 0.539 → 0.350 | −0.189 |

## Flash only · 55 inputs

The heading gives the reason dev has no completed pair. Minima for interrupted requests are excluded.

### 8 + 64 GB · IQ1_S · No CUDA

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [64 cold](samples/01.json) | 2.483 | 0.325 |
| [512 in sequence](samples/02.json) | 2.481 | 0.302 |
| [64 final](samples/03.json) | 2.472 | 0.298 |
| [512 cold](samples/04.json) | 2.418 | 0.306 |
| [1,920](samples/05.json) | 2.496 | 0.309 |
| [3,968](samples/06.json) | 2.494 | 0.304 |
| [8,064](samples/07.json) | 2.492 | 0.304 |
| [16,256](samples/08.json) | 2.488 | 0.304 |
| [32,640](samples/09.json) | 2.482 | 0.304 |
| [65,408 · KV4](samples/10.json) | 2.383 | 0.262 |

### 8 + 96 GB · IQ1_M · TTFT stop

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [3,968](samples/15.json) | 27.099 | 0.288 |
| [8,064](samples/16.json) | 27.098 | 0.355 |
| [16,256](samples/17.json) | 27.093 | 0.355 |
| [32,640](samples/18.json) | 27.085 | 0.355 |
| [65,408](samples/19.json) | 27.089 | 0.355 |
| [130,944](samples/20.json) | 27.087 | 0.355 |

### 12 + 64 GB · IQ1_M · DISCO · stopped

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [Chat 4](samples/24.json) | 1.812 | 0.468 |
| [3,968](samples/26.json) | 2.410 | 0.279 |
| [8,064](samples/27.json) | 2.401 | 0.105 |
| [16,256](samples/28.json) | 2.395 | 0.155 |
| [32,640](samples/29.json) | 2.391 | 0.155 |
| [65,408](samples/30.json) | 2.390 | 0.155 |

### 12 + 96 GB · Q2_0 · TTFT stop

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [3,968](samples/34.json) | 28.585 | 0.441 |
| [8,064](samples/35.json) | 28.571 | 0.436 |
| [16,256](samples/36.json) | 28.568 | 0.436 |
| [32,640](samples/37.json) | 28.562 | 0.436 |
| [65,408](samples/38.json) | 20.488 | 0.420 |
| [130,944](samples/39.json) | 20.489 | 0.420 |
| [262,016](samples/40.json) | 20.486 | 0.420 |

### 16 + 64 GB · Q2_0 · DISCO · stopped

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [3,968](samples/45.json) | 2.342 | 0.447 |
| [8,064](samples/46.json) | 2.331 | 0.441 |
| [16,256](samples/47.json) | 2.320 | 0.436 |
| [32,640](samples/48.json) | 2.311 | 0.432 |
| [65,408](samples/49.json) | 2.296 | 0.426 |
| [98,176](samples/50.json) | 2.285 | 0.420 |

### 16 + 96 GB · Q2_0 · TTFT stop

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [3,968](samples/54.json) | 28.525 | 0.441 |
| [8,064](samples/55.json) | 28.520 | 0.436 |
| [16,256](samples/56.json) | 28.512 | 0.436 |
| [32,640](samples/57.json) | 28.503 | 0.436 |
| [65,408](samples/58.json) | 20.433 | 0.420 |
| [130,944](samples/59.json) | 20.432 | 0.420 |
| [262,016](samples/60.json) | 20.430 | 0.420 |

### 24 + 64 GB · Q2_K_XL · DISCO · stopped

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [Chat 4](samples/64.json) | 1.804 | 0.445 |
| [3,968](samples/66.json) | 2.420 | 0.420 |
| [8,064](samples/67.json) | 2.410 | 0.413 |
| [16,256](samples/68.json) | 2.396 | 0.409 |
| [32,640](samples/69.json) | 2.380 | 0.405 |
| [65,408](samples/70.json) | 2.368 | 0.399 |

### 32 + 64 GB · IQ3_XXS · DISCO · stopped

| Workload | Free RAM (GB) | Free VRAM (GB) |
|---|---:|---:|
| [3,968](samples/74.json) | 2.440 | 0.258 |
| [8,064](samples/75.json) | 2.431 | 0.084 |
| [16,256](samples/76.json) | 2.425 | 0.134 |
| [32,640](samples/77.json) | 2.416 | 0.134 |
| [65,408](samples/78.json) | 2.415 | 0.093 |
| [130,944](samples/79.json) | 2.414 | 0.093 |
| [196,480](samples/80.json) | 2.411 | 0.093 |

### How the minima were measured

A process sampled available CUDA memory and the RAM limit less cgroup `memory.current` at nominal 3 ms intervals. The request window runs from submission to `DONE`. The two minima may occur at different times. Short peaks between samples can be missed. The sample files give both timestamps and the largest sampling interval.
