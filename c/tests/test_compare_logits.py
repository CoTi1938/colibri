"""Regression tests for the streaming, byte-exact logits comparator."""
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "compare_logits.py"
spec = spec_from_file_location("compare_logits", TOOL)
logits = module_from_spec(spec)
spec.loader.exec_module(logits)


def row(*values):
    return struct.pack("<I%df" % len(values), len(values), *values)


class CompareLogits(unittest.TestCase):
    def compare(self, a, b, **kwargs):
        return logits.compare(BytesIO(a), BytesIO(b), **kwargs)

    def test_identical(self):
        a = row(0, 100, -1) + row(-1, 0, 2)
        r = self.compare(a, a, steps=2, width=3)
        self.assertEqual((r["steps"], r["values"], r["different_fp32"]), (2, 6, 0))
        self.assertIsNone(r["first_difference"])
        self.assertIsNone(r["first_top1_change"])

    def test_one_low_bit_does_not_change_top1(self):
        a = row(1, 2)
        b = bytearray(a)
        b[4] ^= 1
        r = self.compare(a, b)
        self.assertEqual(r["different_fp32"], 1)
        self.assertIsNone(r["first_top1_change"])
        self.assertEqual(r["first_difference"], dict(step=1, index=0, left_hex="3f800000", right_hex="3f800001"))

    def test_signed_zero_before_greedy_change(self):
        r = self.compare(row(-0., 1) + row(0, 3), row(0., 1) + row(4, 0))
        self.assertEqual((r["different_steps"], r["different_fp32"]), (2, 3))
        self.assertEqual(r["first_difference"]["step"], 1)
        self.assertEqual(r["first_top1_change"], dict(step=2, left=1, right=0))

    def test_across_chunk_boundary_and_tie(self):
        a = row(*([1.] * 16385))
        b = a[:-4] + struct.pack("<f", 2.)
        r = self.compare(a, b)
        self.assertEqual(r["first_top1_change"], dict(step=1, left=0, right=16384))
        self.assertEqual(r["first_difference"]["index"], 16384)

    def test_malformed_streams(self):
        a, b = row(1, 2), row(3)
        for x, y in [(b"", b""), (a, a+b), (a, b), (a, a[:-1]), (b"a", b"a"),
                     (a+b, a+b), (row(), row()), (a, row(float("inf"), 2)),
                     (row(float("nan")), row(float("nan")))]:
            with self.assertRaises(ValueError):
                self.compare(x, y)
        for shape in [dict(steps=2), dict(width=3)]:
            with self.assertRaises(ValueError):
                self.compare(a, a, **shape)

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_bytes(row(0., 2))
            for expected, data in enumerate([a.read_bytes(), row(-0., 2), b""]):
                b.write_bytes(data)
                result = subprocess.run([sys.executable, str(TOOL), str(a), str(b)], capture_output=True)
                self.assertEqual(result.returncode, expected, result)


if __name__ == "__main__":
    unittest.main()
