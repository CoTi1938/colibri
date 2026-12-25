"""Exercise the actual tier selector and timing feedback without loading weights.

Run this file without arguments for synthetic tests. Pass --trace to validate
a local paired CSV of single-token dispatches. Each column prefix (left_ or
right_) denotes one independent execution. No observed share, cap or handoff
is supplied to the controller. A successful replay need not mean that the two
executions agree.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
TIER = HERE.parent / "vk_tier.c"


def compile_driver(folder, tier):
    # Compile verbatim blocks from the target revision. Keep test probes
    # out of measured production code, including its timing-sensitive path.
    text = tier.read_text(encoding="utf-8")
    selector = text.index("/* The balance: when the device has been the slower side")
    start = text.index("    T.can_balance = 0;", selector)
    end = text.index("    /* With a second device: the primary device", start)
    (folder / "select.inc").write_text(text[start:end], encoding="utf-8")
    start = text.index("    if (T.balance && T.can_balance) {", end)
    end = text.index("    T.inflight = 0;", start)
    (folder / "feedback.inc").write_text(text[start:end], encoding="utf-8")
    exe = folder / "placement"
    subprocess.run(shlex.split(os.environ.get("CC", "cc")) + [
        "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(folder),
        str(HERE / "vk_placement_driver.c"), "-o", str(exe)], check=True)
    return exe


def run(exe, batches):
    for layer, n, balance, resident, eligible, *times in batches:
        if not (0 <= layer < 2**31 and 1 <= n <= 32 and balance in (0, 1)
                and 0 <= resident < (1 << n) and 0 <= eligible <= resident
                and len(times) == 3 and all(math.isfinite(t) and t >= 0 for t in times)):
            raise ValueError("invalid dispatch")
    inputs = "".join(" ".join(map(str, row)) + "\n" for row in batches)
    output = subprocess.run([str(exe)], input=inputs, text=True,
                            stdout=subprocess.PIPE, check=True).stdout.splitlines()
    if len(output) != len(batches):
        raise ValueError("incomplete replay")
    return [(float(a), int(b), int(c), float(d)) for a, b, c, d in
            (line.split() for line in output)]


def replay(exe, rows, side):
    batches, reference = [], []
    for row in rows:
        layer = int(row["layer"])
        ids = tuple(map(int, row[side + "_ids"].split()))
        if not 1 <= len(ids) <= 32 or len(set(ids)) != len(ids):
            raise ValueError("expected 1..32 distinct expert IDs")
        gpu = int(row[side + "_device_mask"])
        eligible = int(row[side + "_eligible_mask"])
        # All eligible ranks were resident. The others cannot be handed off.
        resident = eligible | gpu
        moved = int(row[side + "_moved_mask"])
        if (min(gpu, eligible, moved) < 0 or resident >= (1 << len(ids))
                or bin(resident).count("1") != int(row[side + "_resident_rows"])
                or bin(eligible).count("1") != int(row[side + "_eligible"])
                or moved != (resident ^ gpu)):
            raise ValueError("inconsistent masks at step %s layer %s" % (row["step"], layer))
        batches.append((layer, len(ids), 1, resident, eligible,
                        *(float(row[side + "_" + t + "_ms"]) for t in ("cpu", "join", "gpu"))))
        reference.append((gpu, bin(moved).count("1"), float(row[side + "_share"]), ids))
    result = []
    for row, actual, expected in zip(rows, run(exe, batches), reference):
        before, mask, handed, _ = actual
        gpu, count, share, ids = expected
        # The trace prints the feedback coefficient to seven decimal places.
        # Masks and counts are exact. No model values enter this test.
        if (mask, handed) != (gpu, count) or not math.isclose(before, share, abs_tol=1e-6):
            raise ValueError("%s mismatch at step %s layer %s: %r vs %r" %
                             (side, row["step"], row["layer"], actual, expected))
        result.append(frozenset(e for i, e in enumerate(ids) if mask & (1 << i)))
    print("%s: %d dispatches reproduced, %d CPU handoffs" %
          (side, len(result), sum(ref[1] for ref in reference)))
    return result


def paired_trace(exe, trace):
    with trace.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty placement trace")
    first = int(rows[0]["step"])
    layers = 1 + max(int(row["layer"]) for row in rows)
    if layers <= 0 or len(rows) % layers or any(
        (int(row["step"]), int(row["layer"])) != (first + i // layers, i % layers)
        for i, row in enumerate(rows)
    ):
        raise ValueError("missing or misordered layers")
    left = replay(exe, rows, "left")
    right = replay(exe, rows, "right")
    for row, a, b in zip(rows, left, right):
        if a != b:
            print("First different GPU set at step %s, layer %s. Left only %s, right only %s." %
                  (row["step"], row["layer"], sorted(a - b), sorted(b - a)))
            break
    else:
        print("GPU sets agree throughout.")


# Input fields are layer, width, balance, resident ranks, eligible ranks,
# CPU time, join time and device time in milliseconds.
SLOW = (0, 1, 1, 1, 1, 1, 0.5, 1.5)
FAST = (0, 1, 1, 1, 1, 1, 0, 0.25)


class Placement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.exe = compile_driver(Path(cls.tmp.name), TIER)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_timing_alone_can_move_one_rank(self):
        target = (4, 10, 1, 0b1100101110, 0b1100101110, 1, 0, 0.25)
        a = run(self.exe, [SLOW, SLOW, FAST, SLOW, target])[-1]
        b = run(self.exe, [FAST, SLOW, FAST, FAST, target])[-1]
        self.assertAlmostEqual(a[0], 0.8190355, places=6)
        self.assertEqual(a[1:3], (target[3] ^ (1 << 9), 1))
        self.assertEqual(b[1:3], (target[3], 0))

    def test_only_eligible_groups_move_and_maps_compact(self):
        # The first and the device-only ranks stay even at minimum share.
        a = run(self.exe, [SLOW] * 45 + [(0, 6, 1, 0b110111, 0b010011, 1, 0, 1)])[-1]
        self.assertAlmostEqual(a[0], 0.05)
        self.assertEqual(a[1:3], (0b100101, 2))

    def test_no_feedback_without_a_choice(self):
        rows = [(0, 6, 1, 0, 0, 1, 3, 5), (1, 6, 1, 63, 0, 1, 5, 7),
                (2, 6, 0, 63, 63, 1, 5, 7)]
        result = run(self.exe, [SLOW] * 5 + rows)[-3:]
        for row, (before, gpu, moved, after) in zip(rows, result):
            self.assertEqual((gpu, moved, after), (row[3], 0, before))

    def test_high_rank_and_recovery(self):
        target = (4, 32, 1, 0xffffffff, 0xffffffff, 1, 0, 0.25)
        result = run(self.exe, [SLOW] * 45 + [target] + [FAST] * 64 + [target])
        self.assertEqual(result[45][1:3], (3, 30))
        self.assertEqual(result[-1][0:3], (1.0, 0xffffffff, 0))

    def test_boundaries_and_no_timestamps(self):
        # 0.1 * 1 + 0.02 and 0.8 * 1 are strict thresholds.
        equality = (0, 1, 1, 1, 1, 1, 0.1 + 0.02, 0.8)
        untimed = (0, 1, 1, 1, 1, 1, 0, 0)
        a, b = run(self.exe, [SLOW, equality, untimed])[-2:]
        self.assertEqual(a[0], a[3])
        self.assertGreater(b[3], b[0])

    def test_invalid_inputs(self):
        for bad in [(0, 1, 1, 1, 2, 0, 0, 0), (0, 33, 1, 1, 1, 0, 0, 0),
                    (0, 2, 1, 4, 4, 0, 0, 0), (0, 1, 1, 1, 1, -1, 0, 0),
                    (0, 32, 1, 2**32, 1, 0, 0, 0), (0, 1, 1, 1, 1, 2, math.nan, 0)]:
            with self.assertRaises(ValueError):
                run(self.exe, [bad])
        for bad in [[], [(0, 2, 1, 2, 1, 0, 0, 0)]]:
            with self.assertRaises(subprocess.CalledProcessError) as error:
                run(self.exe, bad)
            self.assertEqual(error.exception.returncode, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--source", type=Path, default=TIER)
    args, unittest_args = parser.parse_known_args()
    if args.trace:
        if unittest_args:
            parser.error("unexpected replay arguments")
        with tempfile.TemporaryDirectory() as tmp:
            paired_trace(compile_driver(Path(tmp), args.source), args.trace)
    else:
        TIER = args.source
        unittest.main(argv=[__file__] + unittest_args)
