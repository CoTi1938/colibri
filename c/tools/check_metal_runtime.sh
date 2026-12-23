#!/usr/bin/env bash
# Run on a free Apple Silicon Mac with recent Command Line Tools, libomp
# and python3. The graph tests generate their own small model.
set -euo pipefail
cd "$(dirname "$0")/.."
suite=${1:-all}
case "$suite" in
    all|bench|chain|graph|engines) ;;
    *) echo "usage: $0 [all|bench|chain|graph|engines]" >&2; exit 2 ;;
esac
out=$(mktemp -d "${TMPDIR:-/tmp}/metal-check.XXXXXXXX")
echo "Logs: $out"
git rev-parse HEAD
sw_vers
clang --version
if [[ $suite == all || $suite == bench ]]; then
    baseline=59cf8b5a08d175074c2d7ea5235442219bfc73ef
    python3 tools/bench_metal_runtime.py --base "$baseline" \
        --csv "$out/paired.csv" 2>&1 | tee "$out/benchmark.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" \
        --rows --csv "$out/rows.csv" 2>&1 | tee "$out/rows.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" \
        --gguf --csv "$out/gguf.csv" 2>&1 | tee "$out/gguf.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" \
        --experts --csv "$out/experts.csv" 2>&1 | tee "$out/experts.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" \
        --decode --csv "$out/decode.csv" 2>&1 | tee "$out/decode.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" \
        --transfers --csv "$out/transfers.csv" 2>&1 | tee "$out/transfers.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" --nvfp4 --csv "$out/nvfp4.csv" 2>&1 | tee "$out/nvfp4.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" --norm --csv "$out/norm.csv" 2>&1 | tee "$out/norm.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" --attention --csv "$out/attention.csv" 2>&1 | tee "$out/attention.log"
    python3 tools/bench_metal_runtime.py --base "$baseline" --router --csv "$out/router.csv" 2>&1 | tee "$out/router.log"
    python3 tools/bench_metal_runtime.py --crossover --rounds 24 \
        --csv "$out/crossover.csv" 2>&1 | tee "$out/crossover.log"
fi
if [[ $suite == all || $suite == chain ]]; then
    make tests/test_qwen36_expert_grid tests/test_qwen36_layer_loader
    ./tests/test_qwen36_layer_loader
    ./tests/test_qwen36_expert_grid
    make test-qwen36-kernels METAL=1 2>&1 | tee "$out/kernels.log"
    grep -Fx 'PASSED: 0 failure(s)' "$out/kernels.log"
    make metal-chain-check METAL=1 2>&1 | tee "$out/chain.log"
    grep -Fx 'PASSED: 0 failed' "$out/chain.log"
fi
if [[ $suite == all || $suite == graph ]]; then
    make -j3 test-qwen36-graph METAL=1 PYTHON=python3 2>&1 | tee "$out/graph.log"
    grep -E '^Ran [1-9][0-9]* tests' "$out/graph.log"
    grep -x 'OK' "$out/graph.log"  # unittest appends a skip count if no device runs the graph
fi
if [[ $suite == all || $suite == engines ]]; then
    make -j3 METAL=1 colibri inkling kimi_k3 qwen38 olmoe mimo glm53 deepseek_v41 deepseek-v4 hy4_flash \
        2>&1 | tee "$out/build.log"
fi
