# Qwen3.8 · free memory at peak use

[Results](base.md) · [Samples](manifests.md) · [Starting limits](starts.tsv)

Each arrow runs from **dev to Flash**. The cells show the lower of the two sampled minima for each program, in decimal GB. Each minimum is taken from submission to `DONE`. RAM headroom is the cgroup limit less `memory.current` and includes the effect of file cache. VRAM headroom is free CUDA memory after the capacity reservation. The RAM and VRAM minima can occur at different times. Sampling was nominally every 3 ms, so shorter peaks can be missed. The sample records give both timestamps and the largest sampling gap.

A dash leaves an incomplete measurement blank. Partial samples, including those taken before a stop, stay in the individual run files. The eight caps apply to one physical card and host. PCIe, CPU and memory bandwidth remain those of the test machine.

### 8 + 64 GB · IQ1_S

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [64 first](samples/01.json) | 64 | — → 2.483 | — → 0.325 | CUDA unavailable |
| [512 in sequence](samples/02.json) | 512 | — → 2.481 | — → 0.302 | CUDA unavailable |
| [64 last](samples/03.json) | 64 | — → 2.472 | — → 0.298 | CUDA unavailable |
| [512 alone](samples/04.json) | 512 | — → 2.418 | — → 0.306 | CUDA unavailable |
| [2K](samples/05.json) | 1,920 | — → 2.496 | — → 0.309 | CUDA unavailable |
| [4K](samples/06.json) | 3,968 | — → 2.494 | — → 0.304 | CUDA unavailable |
| [8K](samples/07.json) | 8,064 | — → 2.492 | — → 0.304 | CUDA unavailable |
| [16K](samples/08.json) | 16,256 | — → 2.488 | — → 0.304 | CUDA unavailable |
| [32K](samples/09.json) | 32,640 | — → 2.482 | — → 0.304 | CUDA unavailable |
| [64K · KV4](samples/10.json) | 65,408 | — → 2.383 | — → 0.262 | CUDA unavailable |

### 8 + 96 GB · IQ1_M

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [64 first](samples/11.json) | 64 | 26.691 → 27.097 | 0.380 → 0.453 | complete |
| [512 in sequence](samples/12.json) | 512 | 26.658 → 27.095 | 0.338 → 0.413 | complete |
| [64 last](samples/13.json) | 64 | 26.652 → 27.095 | 0.338 → 0.413 | complete |
| [2K](samples/14.json) | 1,920 | 26.553 → 27.100 | 0.158 → 0.319 | complete |
| [4K](samples/15.json) | 3,968 | — → 27.099 | — → 0.288 | TTFT stop |
| [8K](samples/16.json) | 8,064 | — → 27.098 | — → 0.355 | TTFT stop |
| [16K](samples/17.json) | 16,256 | — → 27.093 | — → 0.355 | TTFT stop |
| [32K](samples/18.json) | 32,640 | — → 27.085 | — → 0.355 | TTFT stop |
| [64K](samples/19.json) | 65,408 | — → 27.089 | — → 0.355 | TTFT stop |
| [128K](samples/20.json) | 130,944 | — → 27.087 | — → 0.355 | TTFT stop |

### 12 + 64 GB · IQ1_M

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [Chat 1](samples/21.json) | 174 | 23.244 → 2.188 | 0.904 → 0.537 | RAM volume |
| [Chat 2](samples/22.json) | 1,579 | 22.981 → 2.060 | 0.724 → 0.466 | RAM volume |
| [Chat 3](samples/23.json) | 1,745 | 22.848 → 1.940 | 0.680 → 0.451 | RAM volume |
| [Chat 4](samples/24.json) | 2,204 | — → 1.812 | — → 0.468 | read stop |
| [2K](samples/25.json) | 1,920 | 23.266 → 2.420 | 1.946 → 0.451 | RAM volume |
| [4K](samples/26.json) | 3,968 | — → 2.410 | — → 0.279 | read stop |
| [8K](samples/27.json) | 8,064 | — → 2.401 | — → 0.105 | read stop |
| [16K](samples/28.json) | 16,256 | — → 2.395 | — → 0.155 | read stop |
| [32K](samples/29.json) | 32,640 | — → 2.391 | — → 0.155 | read stop |
| [64K](samples/30.json) | 65,408 | — → 2.390 | — → 0.155 | read stop |

### 12 + 96 GB · Q2_0

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [64 first](samples/31.json) | 64 | 24.136 → 28.589 | 0.913 → 0.510 | complete |
| [512 in sequence](samples/32.json) | 512 | 24.045 → 28.578 | 0.684 → 0.470 | complete |
| [2K](samples/33.json) | 1,920 | 24.005 → 28.593 | 0.690 → 0.439 | complete |
| [4K](samples/34.json) | 3,968 | — → 28.585 | — → 0.441 | TTFT stop |
| [8K](samples/35.json) | 8,064 | — → 28.571 | — → 0.436 | TTFT stop |
| [16K](samples/36.json) | 16,256 | — → 28.568 | — → 0.436 | TTFT stop |
| [32K](samples/37.json) | 32,640 | — → 28.562 | — → 0.436 | TTFT stop |
| [64K](samples/38.json) | 65,408 | — → 20.488 | — → 0.420 | TTFT stop |
| [128K](samples/39.json) | 130,944 | — → 20.489 | — → 0.420 | TTFT stop |
| [256K](samples/40.json) | 262,016 | — → 20.486 | — → 0.420 | TTFT stop |

### 16 + 64 GB · Q2_0

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [64 first](samples/41.json) | 64 | 20.967 → 2.422 | 0.913 → 0.552 | RAM volume |
| [512 in sequence](samples/42.json) | 512 | 20.863 → 2.412 | 0.684 → 0.512 | RAM volume |
| [64 last](samples/43.json) | 64 | 20.856 → 2.393 | 0.684 → 0.504 | RAM volume |
| [2K](samples/44.json) | 1,920 | 20.697 → 2.353 | 0.690 → 0.481 | RAM volume |
| [4K](samples/45.json) | 3,968 | — → 2.342 | — → 0.447 | read stop |
| [8K](samples/46.json) | 8,064 | — → 2.331 | — → 0.441 | read stop |
| [16K](samples/47.json) | 16,256 | — → 2.320 | — → 0.436 | read stop |
| [32K](samples/48.json) | 32,640 | — → 2.311 | — → 0.432 | read stop |
| [64K](samples/49.json) | 65,408 | — → 2.296 | — → 0.426 | read stop |
| [96K](samples/50.json) | 98,176 | — → 2.285 | — → 0.420 | read stop |

### 16 + 96 GB · Q2_0

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [64 first](samples/51.json) | 64 | 24.145 → 28.445 | 0.913 → 0.510 | complete |
| [512 in sequence](samples/52.json) | 512 | 24.095 → 28.442 | 0.684 → 0.470 | complete |
| [2K](samples/53.json) | 1,920 | 24.009 → 28.530 | 0.690 → 0.439 | complete |
| [4K](samples/54.json) | 3,968 | — → 28.525 | — → 0.441 | TTFT stop |
| [8K](samples/55.json) | 8,064 | — → 28.520 | — → 0.436 | TTFT stop |
| [16K](samples/56.json) | 16,256 | — → 28.512 | — → 0.436 | TTFT stop |
| [32K](samples/57.json) | 32,640 | — → 28.503 | — → 0.436 | TTFT stop |
| [64K](samples/58.json) | 65,408 | — → 20.433 | — → 0.420 | TTFT stop |
| [128K](samples/59.json) | 130,944 | — → 20.432 | — → 0.420 | TTFT stop |
| [256K](samples/60.json) | 262,016 | — → 20.430 | — → 0.420 | TTFT stop |

### 24 + 64 GB · Q2_K_XL

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [Chat 1](samples/61.json) | 174 | 11.551 → 2.181 | 0.854 → 0.514 | RAM volume |
| [Chat 2](samples/62.json) | 1,579 | 11.287 → 2.052 | 0.673 → 0.443 | RAM volume |
| [Chat 3](samples/63.json) | 1,745 | 11.155 → 1.932 | 0.663 → 0.428 | RAM volume |
| [Chat 4](samples/64.json) | 2,204 | — → 1.804 | — → 0.445 | read stop |
| [2K](samples/65.json) | 1,920 | 11.619 → 2.430 | 1.896 → 0.418 | RAM volume |
| [4K](samples/66.json) | 3,968 | — → 2.420 | — → 0.420 | read stop |
| [8K](samples/67.json) | 8,064 | — → 2.410 | — → 0.413 | read stop |
| [16K](samples/68.json) | 16,256 | — → 2.396 | — → 0.409 | read stop |
| [32K](samples/69.json) | 32,640 | — → 2.380 | — → 0.405 | read stop |
| [64K](samples/70.json) | 65,408 | — → 2.368 | — → 0.399 | read stop |

### 32 + 64 GB · IQ3_XXS

| Workload | Input | Free RAM in GB | Free VRAM in GB | dev outcome |
|---|---:|---:|---:|---|
| [64 first](samples/71.json) | 64 | 7.830 → 2.443 | 0.764 → 0.529 | RAM volume |
| [512 in sequence](samples/72.json) | 512 | 7.764 → 2.433 | 0.722 → 0.489 | RAM volume |
| [2K](samples/73.json) | 1,920 | 7.539 → 2.451 | 0.539 → 0.350 | RAM volume |
| [4K](samples/74.json) | 3,968 | — → 2.440 | — → 0.258 | read stop |
| [8K](samples/75.json) | 8,064 | — → 2.431 | — → 0.084 | read stop |
| [16K](samples/76.json) | 16,256 | — → 2.425 | — → 0.134 | read stop |
| [32K](samples/77.json) | 32,640 | — → 2.416 | — → 0.134 | read stop |
| [64K](samples/78.json) | 65,408 | — → 2.415 | — → 0.093 | read stop |
| [128K](samples/79.json) | 130,944 | — → 2.414 | — → 0.093 | read stop |
| [192K](samples/80.json) | 196,480 | — → 2.411 | — → 0.093 | read stop |
