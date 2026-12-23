#!/usr/bin/env python3
"""Compare the working Metal runtime with a Git revision on one Mac.

python3 c/tools/bench_metal_runtime.py --base 59cf8b5a --rounds 12
Add --rows or --gguf to time products, including a byte comparison of the
output of both builds. Both use the current driver and headers. Each embeds
its own Metal source. Results measure time per operation, not tokens/s.
"""
import argparse
import contextlib
import csv
import pathlib
import statistics
import subprocess
import tempfile

C = pathlib.Path(__file__).resolve().parents[1]
CASES = ("lookup", "copy", "add", "mixed")
PROJECTIONS = ("f4-s1", "f4-s4", "f4-s8", "f4-s32", "f1-s32", "f7-s32", "f10-s32", "f11-s32", "f12-s32")


def build(folder, label, revision, rows):
    root = folder / label
    (root / "metal").mkdir(parents=True)
    sources = ["qwen36_metal.m", "metal/chain.metal", "metal/qwen36.metal"]
    extra = ["vk_metal.c", "vk_metal_tier.c"] if rows else []
    for path in sources + extra:
        data = (subprocess.check_output(["git", "show", revision + ":c/" + path], cwd=C)
                if revision else (C / path).read_bytes())
        (root / path).write_bytes(data)
    obj = root / "runtime.o"
    exe = root / "bench"
    subprocess.run(["clang", "-O2", "-std=gnu2x", "-fobjc-arc", "-I.", "-c",
                    root / "qwen36_metal.m", "-o", obj], cwd=C, check=True)
    driver = "tests/bench_metal_rows.c" if rows else "tests/bench_metal_runtime.c"
    subprocess.run(["clang", "-O3", "-std=gnu2x", "-I.", "-DCOLI_VULKAN", "-DCOLI_METAL",
                    driver, obj, *(root / path for path in extra), "-framework", "Metal",
                    "-framework", "Foundation", "-o", exe], cwd=C, check=True)
    return exe


def sample(proc, cases):
    proc.stdin.write("\n")
    proc.stdin.flush()
    values = {}
    for expected in cases:
        line = proc.stdout.readline().strip()
        if not line.startswith(expected + " "):
            raise RuntimeError(f"expected {expected}, received {line!r} from {proc.args}")
        case, record, total = line.split()
        values[case] = (float(record), float(total))
    if proc.stdout.readline().strip() != "ok":
        raise RuntimeError(f"result check failed in {proc.args}")
    return values


def compare(exes, rounds, projections, gguf):
    rows = []
    cases = PROJECTIONS if projections else CASES
    if gguf:
        cases = tuple(f"f{fmt}-s{s}" for fmt in (108, 112, 113, 114) for s in (1, 4, 32))
    stages = ("gpu", "total") if projections else ("record", "total")
    files = [exe.with_suffix(".bin") for exe in exes]
    with contextlib.ExitStack() as stack:
        procs = []
        for exe, result in zip(exes, files):
            args = [exe, result] if projections else [exe]
            if gguf:
                args.append("--gguf")
            proc = stack.enter_context(subprocess.Popen(args, text=True, stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE))
            procs.append(proc)
            sample(proc, cases)
        if projections:
            before, after = (path.read_bytes() for path in files)
            if not before or len(before) != len(after):
                raise RuntimeError(f"invalid snapshot lengths {len(before)}, {len(after)}")
            if before != after:
                count = sum(before[i:i+4] != after[i:i+4] for i in range(0, len(before), 4))
                raise RuntimeError(f"{count} of {len(before) // 4} matrix outputs differ")
            print(f"Identical output across both builds ({len(before) // 4} floats).")
        for proc in procs:
            sample(proc, cases)
        for i in range(rounds):
            pair = [None, None]
            for j in (i % 2, 1 - i % 2):
                pair[j] = sample(procs[j], cases)
            for case in cases:
                for k, stage in enumerate(stages):
                    if case == "lookup" and k:
                        continue
                    rows.append((i + 1, case, stage, pair[0][case][k], pair[1][case][k]))
        for proc in procs:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"failed to shut down {proc.args}")
    return rows


def report(rows):
    print("case     stage     base ns/op   new ns/op   median paired change   lower time")
    for case, stage in dict.fromkeys((r[1], r[2]) for r in rows):
        pairs = [(old, new) for _, c, s, old, new in rows if (c, s) == (case, stage)]
        old, new = map(statistics.median, zip(*pairs))
        if any(a <= 0 or b <= 0 for a, b in pairs):
            print(f"{case:8} {stage:7} timing unavailable")
            continue
        change = statistics.median(100 * (b / a - 1) for a, b in pairs)
        faster = sum(b < a for a, b in pairs)
        print(f"{case:8} {stage:7} {old:12.1f} {new:11.1f} {change:20.1f}% {faster:7}/{len(pairs)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Git revision with the original qwen36_metal.m")
    parser.add_argument("--rounds", default=12, type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gguf", action="store_true", help="compare GGUF products and check the output bytes")
    mode.add_argument("--rows", action="store_true", help="compare multi-row products and check the output bytes")
    parser.add_argument("--csv", type=pathlib.Path)
    parser.add_argument("--build-only", action="store_true", help="compile and link without using the GPU")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be even and at least 2")
    rev = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                   args.base + "^{commit}"], cwd=C, text=True).strip()
    print("Base revision", rev, flush=True)
    with tempfile.TemporaryDirectory() as temp:
        folder = pathlib.Path(temp)
        matrix = args.rows or args.gguf
        exes = [build(folder, "base", rev, matrix), build(folder, "candidate", None, matrix)]
        if args.build_only:
            return
        rows = compare(exes, args.rounds, matrix, args.gguf)
    report(rows)
    if args.csv:
        with args.csv.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("round", "case", "stage", "base_ns", "candidate_ns"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
