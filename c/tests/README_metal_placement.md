# Reproducing changes in Metal expert placement

This check runs two qwen38 executables in A B B A order. Each process receives the same byte-tokenized prompt in server mode. It emits all 32 vectors before sampling. The comparison checks the individual FP32 words, including signed zero, and the boundaries and bytes of all response frames. It also compares each revision to itself.

The fixture uses 128 routed experts per layer, top-10 routing, four layers, synthetic IQ2_XXS gate and up matrices and IQ4_NL down matrices. The GGUF is about 39 MiB and the Metal tier budget is about 22.5 MiB. A skewed router exercises cached and cold experts. The log must show actual file loads and streamed experts. The fixture fits in system RAM. Use the full checkpoint separately for SSD throughput, latency, memory and release claims.

On an Apple Silicon Mac with a working Metal device, build each checkout with the same compiler and flags.

~~~sh
make -C "$BASE/c" -j1 METAL=1 qwen38
make -C "$TEST/c" -j1 METAL=1 qwen38
python3 -B c/tests/check_qwen38_streaming.py "$BASE/c/qwen38" "$TEST/c/qwen38" \
    --out auto-1024 --prompt 1024
~~~

The output directory must be new. It holds a report, the pre-sampling vectors, framed responses and logs. The generated weights are temporary. Exit status 0 requires agreement in all four comparisons. A difference returns 1. Treat any other failure, absent report or unavailable device as an incomplete test.

For the direct-read path add --wide. The generated GGUF is about 60 MiB. Gate and up matrices contain 67,584 bytes each and down matrices contain 147,456 bytes. All three cross the engine's 64 KiB direct-read cutoff. On macOS, the generator and its checksum pass request F_NOCACHE on just their own descriptors. Expert cache misses do not measure physical disk traffic. Use the operating system counters for that.

| Mode | Explicit controls | What is free to change |
| --- | --- | --- |
| auto | None beyond the common workload and tier budget | Initial placement, load balancing, upload scheduling and streaming threshold |
| tier | DECODE=1 | Load balancing, upload scheduling and streaming threshold |
| split | DECODE=1, BALANCE=0 | Upload scheduling and streaming threshold |
| fixed | DECODE=1, BALANCE=0, SYNC=1, STREAM_ROWS=9 | The engine still chooses experts from the actual inputs |

Each setting in the table has the COLI_VK_TIER_ prefix. Run diagnostic modes separately with the same prompt and a new directory. A successful diagnostic does not clear a failure in auto. Neither binary sees the other's output during generation.

If A1 and A2 disagree, first compare the selected decode path, measured startup wait and number of handoffs in the report. The choice at startup is based on an unrounded measurement. A displayed 200 microseconds can be on either side of the threshold. Matching handoff counts alone do not prove equal placement.

The following CPU-only tests use a C compiler and Python's standard library.

~~~sh
python3 -B c/tests/test_vk_placement.py
python3 -B c/tests/test_compare_logits.py
python3 -B c/tests/test_streaming_response.py
~~~

The placement test extracts the selector and timing feedback directly from vk_tier.c. Its optional --trace file contains paired single-token dispatches. Each row has step and layer followed by left_ and right_ fields for ids, share, resident_rows, eligible, device_mask, eligible_mask, moved_mask, cpu_ms, join_ms and gpu_ms. IDs are space-separated in routing order. Bit zero denotes the first rank. Each side is replayed independently. Reproducing a recorded decision verifies the controller for those recorded observations. It does not rerun inference.
