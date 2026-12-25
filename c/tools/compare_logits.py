#!/usr/bin/env python3
"""Compare two streams of little-endian uint32 length + FP32 logits per step.

Exit 0 for byte identity, 1 for any different bit, 2 for invalid data.
Steps are one-based. Token/word indices are zero-based. The first top-1
difference is diagnostic only and never decides whether the test passes.
"""
from argparse import ArgumentParser
from array import array
import json
from math import isfinite
from pathlib import Path
import struct
import sys


def fp32(data):
    block = array("f", data)
    if sys.byteorder != "little":
        block.byteswap()
    if not all(map(isfinite, block)):
        raise ValueError("nonfinite logit")
    return block


def compare(left, right, steps=None, width=None):
    if array("f").itemsize != 4:
        raise ValueError("requires four-byte floats")
    out = dict(steps=0, values=0, different_steps=0, different_fp32=0,
               first_difference=None, first_top1_change=None)
    while True:
        a, b = left.read(4), right.read(4)
        if not a and not b:
            break
        step = out["steps"] + 1
        if a != b or len(a) != 4:
            raise ValueError("missing or different headers at step %d" % step)
        n, = struct.unpack("<I", a)
        if n == 0 or (width is not None and n != width):
            raise ValueError("unexpected vocabulary size at step %d" % step)
        width = n
        best_a = best_b = -float("inf")
        changed = 0
        for offset in range(0, n, 16384):
            size = 4 * min(16384, n - offset)
            a, b = left.read(size), right.read(size)
            if len(a) != size or len(b) != size:
                raise ValueError("truncated logits at step %d" % step)
            va = fp32(a)
            vb = va if a == b else fp32(b)
            peak_a = max(va)
            peak_b = peak_a if va is vb else max(vb)
            if peak_a > best_a:
                best_a, top_a = peak_a, offset + va.index(peak_a)
            if peak_b > best_b:
                best_b, top_b = peak_b, offset + vb.index(peak_b)
            if a != b:
                # The word comparison deliberately distinguishes signed zero.
                pairs = zip(struct.iter_unpack("<I", a), struct.iter_unpack("<I", b))
                for i, ((x,), (y,)) in enumerate(pairs):
                    if x != y:
                        changed += 1
                        if out["first_difference"] is None:
                            out["first_difference"] = dict(step=step, index=offset + i,
                                                           left_hex="%08x" % x, right_hex="%08x" % y)
        if top_a != top_b and out["first_top1_change"] is None:
            out["first_top1_change"] = dict(step=step, left=top_a, right=top_b)
        out["steps"] = step
        out["values"] += n
        out["different_steps"] += int(changed > 0)
        out["different_fp32"] += changed
    if not out["steps"] or (steps is not None and steps != out["steps"]):
        raise ValueError("unexpected step count: %d" % out["steps"])
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--steps", type=int, help="required number of steps")
    parser.add_argument("--width", type=int, help="required logits per step")
    args = parser.parse_args()
    try:
        with args.left.open("rb") as a, args.right.open("rb") as b:
            report = compare(a, b, args.steps, args.width)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return int(report["different_fp32"] != 0)


if __name__ == "__main__":
    sys.exit(main())
