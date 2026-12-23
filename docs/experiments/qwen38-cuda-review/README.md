# Qwen3.8 Flash · results and correctness on RTX PRO 6000 Blackwell Server Edition

**[Throughput](16-qwen38-flash/base.md)** · **[TTFT and total time](16-qwen38-flash/latency.md)** · **[Free RAM and VRAM](16-qwen38-flash/memory.md)** · [All 20 review steps](pull-requests.md)

[Start at step 1](https://github.com/CoTi1938/colibri/pull/40) · [Enable Flash](https://github.com/CoTi1938/colibri/pull/55) · [Measure the context curve](https://github.com/CoTi1938/colibri/pull/58) · [Review the diagnostics](https://github.com/CoTi1938/colibri/pull/59)

| What was checked | Results | Check the data |
|---|---|---|
| FP32 logits, token choices and text | [605 requests](16-qwen38-flash/correctness.txt) · [Conditions and limits](16-qwen38-flash/method.md) | [Case table](16-qwen38-flash/matrix.tsv) · [Digests](16-qwen38-flash/hashes.tsv) · [Other observations](16-qwen38-flash/other-runs.json) |
| Full candidate vs dev | [80 workloads](16-qwen38-flash/base.md) · [New-token prefill](16-qwen38-flash/prefill.md) | [Manifests and samples](16-qwen38-flash/manifests.md) |
| NVIDIA and Linux tests | [CUDA executables and host suites](cuda-tests.md) | [1,153 chain checks](cuda/chain.tsv) · [Log hashes](cuda/logs.tsv) |
| Integration on dev | [20 steps on macOS](integration.md) | [263 commands](host/commands.tsv) · [Trees and revisions](integration.json) |

**What matched?** All 77,440 FP32 vectors, greedy choices and 605 replies matched under the recorded conditions. The original reference used the same memory limits in 355 cases. In 136 it had different limits. The other 114 used diagnostic versions of the reference. The candidate ran Flash in 570 cases and paged K/V in 35. Automatic placement can give different logits.

**What was timed?** Flash finished twice on all 80 inputs. Both engines finished twice on 25. Ten had no observed weight reads. The remaining 15 completed pairs used a RAM-backed volume. The timing records have two samples per engine at most. They fall below the project minimum for a performance claim.

**Which code ran?** The logit reference starts at `e5235741`. The timer used `dev f041a45c`. The measured candidate tree was `f9fcdb67` in both studies. The review series ends at `e707263e` on `f041a45c`. The GPU measurements belong to the earlier tree. Step 16 connects the schedule, step 19 adds measurement tools and step 20 isolates service diagnostics.

Run `python3 -B check_tables.py` to [check the timing tables](check_tables.py) directly against the stored samples. The [offline checker](verify.py) uses the Python standard library. Run `python3 -B verify.py` from this directory. It recomputes counts, digest sequences and timing statistics from the included evidence. Repeating inference requires the original inputs and model files. Neither prompts nor output text are included.
