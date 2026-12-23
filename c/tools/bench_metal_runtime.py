#!/usr/bin/env python3
"""Compare the working Metal runtime with a Git revision on one Mac.

python3 c/tools/bench_metal_runtime.py --base 59cf8b5a --rounds 12
Both builds use the current benchmark, headers and shaders to isolate the
Objective-C runtime. Results measure time per operation, not tokens/s.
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


def build(folder, label, runtime):
    source = folder / (label + ".m")
    obj = source.with_suffix(".o")
    exe = folder / label
    source.write_bytes(runtime)
    subprocess.run(["clang", "-O2", "-std=gnu2x", "-fobjc-arc", "-I.", "-c", source,
                    "-o", obj], cwd=C, check=True)
    subprocess.run(["clang", "-O2", "-std=c11", "tests/bench_metal_runtime.c", obj,
                    "-framework", "Metal", "-framework", "Foundation", "-o", exe], cwd=C, check=True)
    return exe


def sample(proc):
    proc.stdin.write("\n")
    proc.stdin.flush()
    values = {}
    for expected in CASES:
        line = proc.stdout.readline().strip()
        if not line.startswith(expected + " "):
            raise RuntimeError(f"expected {expected}, received {line!r} from {proc.args}")
        case, record, total = line.split()
        values[case] = (float(record), float(total))
    if proc.stdout.readline().strip() != "ok":
        raise RuntimeError(f"result check failed in {proc.args}")
    return values


def compare(exes, rounds):
    rows = []
    with contextlib.ExitStack() as stack:
        procs = [stack.enter_context(subprocess.Popen([exe], text=True, stdin=subprocess.PIPE,
                                                     stdout=subprocess.PIPE)) for exe in exes]
        for proc in procs:
            sample(proc)  # includes the first compilation and dispatch of each kernel
            sample(proc)
        for i in range(rounds):
            pair = [None, None]
            for j in (i % 2, 1 - i % 2):
                pair[j] = sample(procs[j])
            for case in CASES:
                for k, stage in enumerate(("record", "total")):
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
        change = statistics.median(100 * (b / a - 1) for a, b in pairs)
        faster = sum(b < a for a, b in pairs)
        print(f"{case:8} {stage:7} {old:12.1f} {new:11.1f} {change:20.1f}% {faster:7}/{len(pairs)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Git revision with the original qwen36_metal.m")
    parser.add_argument("--rounds", default=12, type=int)
    parser.add_argument("--csv", type=pathlib.Path)
    parser.add_argument("--build-only", action="store_true", help="compile and link without using the GPU")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be even and at least 2")
    rev = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                   args.base + "^{commit}"], cwd=C, text=True).strip()
    print("Base revision", rev, flush=True)
    baseline = subprocess.check_output(["git", "show", rev + ":c/qwen36_metal.m"], cwd=C)
    with tempfile.TemporaryDirectory() as temp:
        folder = pathlib.Path(temp)
        exes = [build(folder, "base", baseline),
                build(folder, "candidate", (C / "qwen36_metal.m").read_bytes())]
        if args.build_only:
            return
        rows = compare(exes, args.rounds)
    report(rows)
    if args.csv:
        with args.csv.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("round", "case", "stage", "base_ns", "candidate_ns"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
