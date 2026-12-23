#!/usr/bin/env python3
"""Compare the working Metal runtime with a Git revision on one Mac.

python3 c/tools/bench_metal_runtime.py --base 59cf8b5a --rounds 12
Use --rows, --gguf, --experts, --nvfp4, --decode, --attention, --norm, --router or --transfers to compare
output bytes. Both builds use the current driver and headers, each with
its own Metal source. --router and --norm check the baseline, then time both paths
in the same process. Use --crossover without --base for adjacent decode
timings on the same buffers. Results measure time per operation, not tokens/s.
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
PROJECTIONS = ("f4-s1", "f4-s4", "f4-s8", "f4-s32", "f1-s32", "f7-s32", "f10-s32", "f11-s32", "f12-s32",
               "f10-s1", "f10-s4", "f11-s1", "f11-s4", "f14-s1", "f14-s4", "f14-s32")


def build(folder, label, revision, rows, crossover=False, transfers=False, router=False, norm=False, attention=False, nvfp4=False):
    root = folder / label
    (root / "metal").mkdir(parents=True)
    sources = ["qwen36_metal.m", "metal/chain.metal", "metal/qwen36.metal"]
    if rows:
        sources.append("vk_metal_int.h")
    extra = ["vk_metal.c", "vk_metal_tier.c"] if rows else []
    for path in sources + extra:
        data = (subprocess.check_output(["git", "show", revision + ":c/" + path], cwd=C)
                if revision else (C / path).read_bytes())
        (root / path).write_bytes(data)
    flags = ["-DQ36_BENCH_EXPERT_VECTORS"] if crossover else []
    if router and not revision:
        flags.append("-DQ36_BENCH_ROUTER")
    if nvfp4:
        flags.append("-DCOLI_BENCH_NVFP4")
    if norm and not revision:
        flags.append("-DCOLI_BENCH_NORM")
    obj = root / "runtime.o"
    exe = root / "bench"
    subprocess.run(["clang", *flags, "-O2", "-std=gnu2x", "-fobjc-arc", "-I.", "-c",
                    root / "qwen36_metal.m", "-o", obj], cwd=C, check=True)
    driver = "tests/bench_metal_rows.c" if rows else "tests/bench_metal_runtime.c"
    if attention:
        driver = "tests/bench_metal_attention.c"
    elif norm:
        driver = "tests/bench_metal_norm.c"
    elif router:
        driver = "tests/bench_metal_router.c"
    elif transfers:
        driver = "tests/bench_metal_transfers.c"
    subprocess.run(["clang", *flags, "-O3", "-std=gnu2x", "-I.", "-DCOLI_VULKAN", "-DCOLI_METAL",
                    driver, obj, *(root / path for path in extra), "-framework", "Metal",
                    "-framework", "Foundation", "-o", exe], cwd=C, check=True)
    return exe


def sample(proc, cases, command="\n"):
    proc.stdin.write(command)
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


def equal_outputs(files):
    sizes = [p.stat().st_size for p in files]
    if not sizes[0] or sizes[0] != sizes[1] or sizes[0] % 4:
        raise RuntimeError(f"invalid snapshot lengths {sizes}")
    with files[0].open("rb") as old, files[1].open("rb") as new:
        pos = 0
        while data := old.read(65536):
            other = new.read(len(data))
            if data != other:
                first = next(i for i, (x, y) in enumerate(zip(data, other)) if x != y)
                raise RuntimeError(f"outputs differ at float {(pos + first) // 4}")
            pos += len(data)
    print(f"Identical output across both builds ({sizes[0]} bytes).")


def compare(exes, args):
    cases = CASES
    extra = []
    if args.attention:
        shapes = ((1, 63, 64), (1, 512, 128), (1, 2048, 128), (32, 0, 128), (32, 256, 128), (3, 511, 256))
        cases = tuple(f"{op}{bits}-s{s}-p{pos}-d{d}" for op in ("a", "r") for bits in (32, 16)
                      for s, pos, d in shapes)
    elif args.norm:
        dims = (32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 4608, 5120, 6144, 7168, 8192)
        cases = tuple(f"n{n}-d{d}" for n in (1, 8, 32, 128) for d in dims)
    elif args.router:
        cases = tuple(f"r{r}-e{e}" for e in (16, 32, 64, 128, 256) for r in (1, 8, 9, 32, 128, 512, 1024, 2048))
        cases += ("d8-i256-o32", "d9-i259-o35", "d64-i256-o32", "d65-i259-o129", "d128-i512-o64")
        cases += tuple(f"d{r}-i2048-o256" for r in (8, 9, 32, 128, 512))
    elif args.transfers:
        cases = tuple(f"kv{bits}-{n}" for bits in (32, 16) for n in (1, 8, 64, 256))
        cases += ("single-8192", "burst-128", "burst-4096", "single-262144")
    elif args.decode or args.crossover:
        cases = ("top1", "top2", "top4", "top8")
        extra = ["--decode"]
    elif args.nvfp4:
        cases = ("e40-1-0", "e40-16-0", "e40-40-0", "e40-65-0", "e40-9-33")
        extra = ["--experts"]
    elif args.experts:
        cases = ("e13-1-0", "e13-16-0", "e13-40-0", "e13-65-0", "e13-9-33")
        extra = ["--experts"]
    elif args.gguf:
        cases = tuple(f"f{fmt}-s{s}" for fmt in (108, 112, 113, 114, 139, 140) for s in (1, 4, 32))
        extra = ["--gguf"]
    elif args.rows:
        cases = PROJECTIONS
    matrix = bool(args.rows or args.transfers or args.router or args.norm or args.attention or extra)
    stages = ("gpu", "total") if matrix and not args.transfers else ("record", "total")
    files = [exe.with_suffix(".bin") for exe in exes]

    paired = args.router or args.norm

    @contextlib.contextmanager
    def worker(j):
        cmd = [exes[j], files[j], *extra] if matrix else [exes[j]]
        with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            if paired:
                if proc.stdout.readline().strip() != "ok":
                    raise RuntimeError(f"snapshot failed in {proc.args}")
            elif not args.crossover:
                sample(proc, cases)
                sample(proc, cases)
            yield proc
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"failed to shut down {proc.args}")

    runs = [[], []]
    if args.crossover or paired:
        if paired:
            with worker(0):
                pass  # The baseline writes its snapshot on startup.
            print("Single process. A = original kernel, B = optimized kernel.")
        else:
            print("Single process. A = generic, B = specialized GGUF expert vectors.")
        with worker(1 if paired else 0) as proc:
            if paired:
                equal_outputs(files)
            runs = [[{} for _ in range(args.rounds)] for _ in range(2)]
            for index, case in enumerate(cases):
                commands = ((f"{index} 0\n", f"{index} 1\n") if paired
                            else "ABCDEFGH"[2 * index:2 * index + 2])
                for i in range(-4, args.rounds):
                    for j in (i % 2, 1 - i % 2):
                        record = sample(proc, (case,), commands[j])
                        if i >= 0:
                            runs[j][i].update(record)
    elif args.serial:
        # Keep only one driver and one set of Metal pipelines resident.
        # Collect two equal blocks per build, reversing the order halfway.
        print("Serial runs in ABBA order. Timing pairs are across blocks.")
        for j in (0, 1, 1, 0):
            with worker(j) as proc:
                runs[j].extend(sample(proc, cases) for _ in range(args.rounds // 2))
            if matrix and len(runs[0]) == len(runs[1]):
                equal_outputs(files)
    else:
        with worker(0) as a, worker(1) as b:
            if matrix:
                equal_outputs(files)
            for i in range(args.rounds):
                for j in (i % 2, 1 - i % 2):
                    runs[j].append(sample((a, b)[j], cases))
    return [(i + 1, case, stage, a[case][k], b[case][k])
            for i, (a, b) in enumerate(zip(*runs))
            for case in cases for k, stage in enumerate(stages)
            if case != "lookup" or k == 0]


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
    parser.add_argument("--base", help="Git revision with the original qwen36_metal.m")
    parser.add_argument("--rounds", default=12, type=int)
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument("--serial", action="store_true", help="keep a single Metal driver resident at a time")
    mode.add_argument("--attention", action="store_true", help="compare ordinary and relative-position attention")
    mode.add_argument("--norm", action="store_true", help="compare shared chain normalization kernels")
    mode.add_argument("--router", action="store_true", help="compare float router projections and ungrouped expert selection")
    mode.add_argument("--transfers", action="store_true", help="compare KV copies and host writes")
    mode.add_argument("--crossover", action="store_true", help="alternate generic and specialized decode in one process")
    mode.add_argument("--decode", action="store_true", help="compare 1 to 8 expert slots for one token")
    mode.add_argument("--experts", action="store_true", help="compare routed experts with small, large and mixed tiles")
    mode.add_argument("--nvfp4", action="store_true", help="compare NVFP4 experts with 2304 inputs and 1152 hidden values")
    mode.add_argument("--gguf", action="store_true", help="compare GGUF products and check the output bytes")
    mode.add_argument("--rows", action="store_true", help="compare multi-row products and check the output bytes")
    parser.add_argument("--csv", type=pathlib.Path)
    parser.add_argument("--build-only", action="store_true", help="compile and link without using the GPU")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be even and at least 2")
    if args.crossover:
        if args.base or args.serial:
            parser.error("--crossover compares the two kernels within one build")
    else:
        if not args.base:
            parser.error("--base is required to compare revisions")
        rev = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                       args.base + "^{commit}"], cwd=C, text=True).strip()
        print("Base revision", rev, flush=True)
    with tempfile.TemporaryDirectory() as temp:
        folder = pathlib.Path(temp)
        if args.crossover:
            exes = [build(folder, "candidate", None, True, crossover=True)]
        else:
            matrix = args.rows or args.gguf or args.nvfp4 or args.experts or args.decode or args.transfers or args.norm
            exes = [build(folder, name, ref, matrix, transfers=args.transfers, router=args.router, norm=args.norm,
                          attention=args.attention, nvfp4=args.nvfp4)
                    for name, ref in (("base", rev), ("candidate", None))]
        if args.build_only:
            return
        rows = compare(exes, args)
    report(rows)
    if args.csv:
        with args.csv.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("round", "case", "stage", "base_ns", "candidate_ns"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
