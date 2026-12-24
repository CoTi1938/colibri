# The chain engines on Metal

[Qwen3.6 on Metal](qwen36-metal.md) · [Vulkan](vulkan.md) · [Environment](ENVIRONMENT.md)

The engines that run their layers as one chain on a GPU (`vk_chain.h`) run it on
Apple's GPU in a `METAL=1` build: qwen38 (Qwen4, Qwen3.8), inkling (Inkling-2),
olmoe, mimo, colibri (GLM-5.2), glm53 (GLM-5.3), kimi_k3 (Kimi K3 and K3.1),
deepseek_v41, deepseek_v4 and hy4_flash. `c/vk_metal.c` implements the chain's
calls with Metal on the Qwen3.6 graph's runtime (`qwen36_metal.m`), and
`c/metal/chain.metal` holds the kernels the graph did not have. The
routed-expert tier in `c/vk_tier.c` uses `c/vk_metal_tier.c` for Metal.
The CPU can fill the device buffers in place because it shares memory
with the GPU.

## Build and run

```sh
make -C c qwen38 inkling METAL=1                # or any engine above; deepseek-v4 for deepseek_v4
COLI_VULKAN=1 ./c/coli serve --model /path/to/qwen4.colibri   # the chain and its tier on the GPU
```

`make -C c metal-chain-check METAL=1` checks every chain op against the CPU,
and `make -C c tests/test_qwen36_kernels METAL=1` checks the GGUF block kernels.
The builds need OpenMP (`brew install libomp`). Without it the Makefile says so
and the CPU side runs on one thread.

## What runs where

- **Prompt**: the chain runs the dense layers (attention, DeltaNet, the shared
  expert) on the GPU, and the tier runs the routed experts of each prompt chunk
  there. The experts a chunk needs and the tier does not hold are streamed
  through its slots. On Metal the tier keeps at least 320 MiB for this, so a
  large RAM cache (`--cap`) does not push the prompt back to the CPU.
- **Decode and verify** (8 rows or fewer): the tier measures the GPU's round
  trip for an empty batch once, when it starts. Under 200 us (Apple Silicon's own
  GPU), the tier takes decode steps too. Above that (a paravirtual GPU at
  0.4-0.7 ms), the routed experts run on the CPU's grouped path from the RAM
  cache, because waiting for each layer's experts cost more than computing them
  (Qwen4 on the VM: 5.4 tok/s with the tier, 8.5-9.2 without).
  `COLI_VK_TIER_DECODE` sets it.
- **MTP drafts** stay on with the chain on Metal.
- **DeepSeek V4**: its routed experts (MXFP4) run on the tier with V4's own
  activation (bf16 roundings, the route weight, E4M3 in blocks of 128 before
  down). The matrices the host keeps (the router, the compressor's rows for the
  CPU's own steps) stay on the CPU unless `COLI_VK_DENSE=1`.
- **Block types** on the GPU: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4 and
  NVFP4 (Inkling-2's experts); per-row int8, int4, MXFP4 (DeepSeek V4's and Kimi
  K3's experts), FP8 E4M3, bf16, f16 and f32. The kernels decode them with the CPU's exact
  decoders' operations.
- **Expert reads**: a GGUF expert's read bypasses the page cache
  (`F_NOCACHE`, `Q38_DIRECT`). Without that, every expert in the RAM cache was
  also held by the system's file cache.

## Models larger than unified memory

The dense chain and the expert tier draw on the same physical memory on
Apple Silicon. When the engine owns a page-aligned GGUF matrix for the
lifetime of the chain, Metal can read the original pages. Inkling also
uses this path for retained BF16 weights. DeepSeek V4.1 shares only
the rows of an output group when that group is a slice of a matrix. For a matrix
ending partway through a page, the loader checks that the original
allocation already covers the whole page. The planner still charges the
payload to the same budget. Temporary rows, mutable expert cache slots
and unsupported layouts keep the ordinary upload path.

On Qwen3.8, Qwen4 and Inkling the tier can read a cold expert directly
into three reserved Metal buffers. It checks the offsets, sizes, block
types and destination strides first. For int8 with 32 weights per scale,
it reads the compressed rows into the end of the destination and expands
them from the front. It publishes only a complete expert. If a matrix
cannot use this route, the ordinary loader handles the entire expert.
This shortcut stays off when load balancing depends on the CPU cache.

On a prompt step, the GPU can write each sub-batch into its final rows
of the existing output buffer. The tier keeps the correspondence with
the original assignments, so each token still sums its experts in rank
order. A buffer that cannot be mapped uses the ordinary output copy.
For int8 and MXFP4 with 32 weights per scale the two projections of a
gated expert can share an input tile. Each dot product keeps its own
accumulation and the original order of additions.

On the host, a bounded queue overlaps GGUF reads and computation. The
engine reserves slots in cache order and waits for every part of an
expert before using its weights. For GGUF layers whose experts stay on
the CPU, GLM-5.3 can reuse a slot after its last CPU consumer. Builds
without OpenMP keep the synchronous reader.

On Hy4 Flash, when the routed experts stay on the CPU, the loader
groups a prompt's distinct experts into windows that fit the existing
cache. Each worker reads one of the three matrices. An identical GGUF
layout can reuse the old buffers. When a decode step fits into the
existing output area and cache, groups of four experts can compute
while the next reads finish. The final sum follows the router's order.

On large prompt steps Qwen3.8, Qwen4 and Inkling can compute a small
group of their CPU experts while a Metal sub-batch is still running.
Each group uses the existing scratch and writes the pair's assigned
output. This requires a fixed split, an empty promotion queue and no
CPU expert eligible for promotion. If a batch fails, the host still
computes all newly assigned pairs. `COLI_VK_TIER_IDLE=0` disables the
overlap.

For prompts of at least 16 rows, grouped-query attention can load the
same key and value for two or four adjacent query heads. These heads
must share a KV head. Each query keeps its own softmax, the same
128-position tiles and the same order of additions. The temporary
storage lives in the threadgroup. This requires no extra KV cache or
device buffer. A short step keeps a threadgroup per query head.

With four index queries, QSA reads each pooled key once for four
independent scores. Selection uses an integer prefix scan within each
SIMD group and shares only the group totals. Equal scores keep their
original order.

On a MiMo MXFP4 GGUF, each layer normally keeps at least as many slots
as the router selects experts per token. When all the experts exceed
physical memory and the minimum alone exceeds a quarter of RAM, layers
can share the storage for that minimum. Each layer retains its extra
slots and logical replacement order. A slot whose storage has moved
reloads the same bytes. This can increase SSD reads while reducing
compression and swap. The engine lends only unpinned buffers after the
step has finished. With load balancing active it keeps the CPU copies
of experts already on the GPU or queued for upload.

DeepSeek V4 also uses the retained GGUF pages. Its MXFP4 loader can
convert three consecutive matrices in place, keeping only the scale
bytes in scratch space. At the minimum cache size and with a fixed
split, the host readers can transfer an idle expert allocation to
another layer. This requires an active chain and tier, a larger expert
set than physical memory and a minimum cache larger than a quarter of
the memory left after the retained dense weights. A cache entry keeps
its key and its place in the replacement order. A reader must reload the
entry before serving it again. A live lease, a load in progress or a pin
prevents reuse.

### Comparing the same arithmetic

Use the same weights, prompt bytes, context, chunk size, thread count,
per-layer cache cap and tier budget on both builds. To fix the placement
policy during the comparison, set these variables on both processes.

```sh
export COLI_VULKAN=1 COLI_VK_CHAIN=1
export COLI_VK_TIER_SYNC=1 COLI_VK_TIER_BALANCE=0
export COLI_VK_TIER_DECODE=1 COLI_VK_TIER_STREAM_ROWS=9
```

Set `COLI_VK_TIER_GB` to the same budget in GiB on both builds. Disable
speculative decoding, lookups and cross-request prefix reuse when checking
one score vector per generated token. These settings are comparison
controls. An adaptive run can change the assignment of an expert between
the CPU and GPU as their times change. Their reduction orders can differ.
A different speculative verification length can also change the low bits.

Compare every byte of the FP32 logits before sampling and every response
frame. Run timing trials separately, alternating revisions in fresh
processes without a logits dump. Record time to first token, rate after
the first token, request wall time, process peak physical footprint, disk
reads and system swap activity. Expert loads reported by the CPU cache
exclude the direct reads into Metal buffers. Use the operating system's
disk counters to compare total bytes read.

## Measured

### 16 GiB Mac mini with an M2 Pro

These requests read an Italian maintenance log of 8,192 tokens and
generated 64 tokens. Each GGUF exceeded physical memory. The table
compares `59cf8b5a` with `ab93c230` at fixed placement, with two fresh
processes per revision in A B B A order. Each round ran all three models.
Request times are medians from submission to completion. The peak is the
higher process footprint including startup.

| Model | First token | Full request | Tokens/s after the first | Peak footprint |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash Next UD-IQ2_XS | 699.64 → 111.08 s | 734.87 → 133.55 s | 1.79 → 2.80 | 13.67 → 9.88 GiB |
| Inkling 2 Mini UD-Q4_K_XL | 139.96 → 96.01 s | 169.93 → 109.58 s | 2.10 → 4.64 | 7.20 → 6.04 GiB |
| Qwen4 35B A3B UD-Q4_K_M | 94.90 → 45.35 s | 111.59 → 59.03 s | 3.78 → 4.61 | 9.97 → 7.02 GiB |

Both builds used six OpenMP threads, an 8,448-token context, 2,048-row
chunks and a 1.25 GiB expert tier. The per-layer CPU cache caps were
10, 8 and 8 respectively. Separate runs compared all 44,588,672 FP32
logits byte for byte with no differences. Faster execution can still
require more SSD traffic. The Qwen3.8 process read 142.68 GiB on the
original and 145.41 GiB on the updated revision.

### Additional prompt changes on the same M2 Pro

The next comparison starts at `ab93c230` and ends at `cd4bf54c`. It
measures the additional changes to the common attention, QSA and
projection kernels. Both Qwen models used the same 8,192 input and 64
generated tokens and the same settings as above. Each round ran these
two models in fresh processes, with the revisions in A B B A order.

| Model | First token | Full request | Tokens/s after the first | Peak footprint |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash Next UD-IQ2_XS | 110.45 → 92.60 s | 132.86 → 114.24 s | 2.81 → 2.91 | 9.88 → 9.87 GiB |
| Qwen4 35B A3B UD-Q4_K_M | 45.01 → 36.08 s | 58.36 → 48.55 s | 4.72 → 5.05 | 7.01 → 7.01 GiB |

These are separate runs of both revisions. Request times fell by
14.0% and 16.8% respectively. Most of the time saved came before the
first token. All 31,784,960 FP32 logits in the separate output checks
matched byte for byte. The CPU cache limits and the Metal budget stayed
the same. Individual process footprints varied by a few MiB.

### Virtual Mac

A 16 GB Mac VM ("Apple M5 Pro (Virtual)", 12 vCPU, paravirtual GPU), a
808-token prompt and 128 new tokens, thinking off:

| | prompt | decode |
| --- | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL (36 GB), CPU engine with MTP | 34 s | 8.3 tok/s |
| the same, chain and tier (the default) | 16 s | 8.8-9.5 tok/s |
| the same, `--cap 75` | 16-17 s | 9.2-10.6 tok/s |
| Inkling-2-Mini UD-Q4_K_XL (17.6 GB), CPU engine | 127 s | 3.0 tok/s |
| the same, chain and tier | 14.4-15.3 s | 3.15-3.4 tok/s |

The model does not fit in RAM, so decode waits on the disk: about 155 of the
250 ms of a Qwen4 forward are expert reads. The RAM plan sizes the expert cache
itself: on macOS, where the expert reads skip the file cache, it keeps half of
the slack it keeps elsewhere, 68 slots a layer on this machine instead of 54.
Back to back there: 56 slots 7.9-8.7 tok/s, 68 slots 9.0-9.8, 75 slots 8.6-10.2
with slower prompts; at 90 slots the system starts to swap.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `COLI_METAL_SPIN_MS` | 2 | how long the host spins on a batch before it sleeps on it |
| `COLI_METAL_XB_FUSED` | on | the tier's GGUF experts on the fused gate/up and down kernels |
| `COLI_VK_TIER_DECODE` | by the round trip | `1` the tier takes decode and verify steps, `0` the CPU does |
| `COLI_VK_TIER_GEMM_ROWS` | 9 on Metal | the rows from which an expert's product runs on the GPU |
| `QWEN36_METAL_EXACT` | off | the GPU's products in the CPU's order of additions (slower; for checks) |
| `QWEN36_EXPERTS_IN_PLACE` | off | the Qwen3.6 graph reads routed experts in place from the file's pages, not copies in the cache's slots (slower on the VM; not measured on a Mac with its own GPU) |

See [ENVIRONMENT.md](ENVIRONMENT.md) for the full rows.

## Comparing Metal revisions

Run the following from the repository root on Apple Silicon with both
revisions available locally. Each comparison builds the baseline from Git
and the candidate from the working tree. A mismatch in the output snapshots
fails the comparison. The drivers use synthetic inputs and need no weights.

```sh
python3 c/tools/bench_metal_runtime.py --base 59cf8b5a --norm --rounds 16 --csv norm.csv
python3 c/tools/bench_metal_runtime.py --base 59cf8b5a --attention --csv attention.csv
python3 c/tools/bench_metal_runtime.py --base 59cf8b5a --rows --csv rows.csv
python3 c/tools/bench_metal_runtime.py --base 59cf8b5a --gguf --csv gguf.csv
```

Add `--serial` with an even number of rounds to keep one driver resident at
a time. The blocks run in ABBA order. Normalization always checks the
baseline first, then alternates the original and selected kernels on the
same buffers in one process. `bash c/tools/check_metal_runtime.sh bench`
runs the full set of microbenchmarks. These report time per operation.
Measure the first token and subsequent tokens with a model separately.

- **Normalization** keeps the original addition tree. Segments of up to
  128 values use a single SIMD group. Widths 129 through 256 take this
  path with eight or more segments. The wider kernels retain scaled inputs
  in registers up to width 7168 and support in-place output.
- **Attention** checks standard and relative attention across 16-bit and
  32-bit KV caches. Each SIMD group reads the same tile of scores to
  reduce the maximum and sum in the original order.
- **Native matrices** reuse inputs across four output channels for FP32,
  BF16 and FP16 when both dimensions are at least 128 and the output
  width is divisible by four. Prompts of at least 16 rows also take this
  path for widths down to 16 outputs and for per-row INT8. The latter
  scales each result after its reduction. The last row tile skips
  incomplete stores.
- **GGUF matrices** select a typed kernel by block format, input width
  and row count. The byte checks include partial output groups, unaligned
  row counts and the exact arithmetic path.
