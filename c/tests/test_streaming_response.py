"""Check the Qwen3.8 test client with local byte streams."""
from io import BytesIO
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_qwen38_streaming as check


class StreamingResponse(unittest.TestCase):
    def test_frames_keep_boundaries_and_binary_payload(self):
        frames = [b"", b"\n", b"a\x00b"] + [b"x"] * (check.STEPS - 3)
        stream = b"ECHO 0 1\nX\n" + b"".join(
            b"DATA 0 %d\n" % len(frame) + frame + b"\n" for frame in frames
        )
        expected = b"".join(struct.pack("<I", len(f)) + f for f in frames)
        done = b"DONE 0 0 %d\n" % check.STEPS
        prof = b"PROF 1.0 64\n"
        for end in (prof + done, done + prof):
            self.assertEqual(check.response(BytesIO(stream + end), 64), expected)

    def test_incomplete_or_malformed(self):
        for stream in (b"", b"ERROR request failed\n", b"DATA 0 4\nx\n",
                       b"DATA 0 -1\n", b"DATA 0 65537\n", b"DONE 0 0 0\nPROF 1.0 64\n"):
            with self.assertRaises(ValueError):
                check.response(BytesIO(stream), 64)

    def test_controls_are_separate(self):
        self.assertEqual(check.MODE["auto"], {})
        self.assertEqual(check.MODE["tier"], {"COLI_VK_TIER_DECODE": "1"})
        self.assertEqual(check.MODE["split"], {"COLI_VK_TIER_DECODE": "1", "COLI_VK_TIER_BALANCE": "0"})
        self.assertEqual(check.MODE["fixed"], dict(check.MODE["split"], COLI_VK_TIER_SYNC="1",
                                                   COLI_VK_TIER_STREAM_ROWS="9"))


if __name__ == "__main__":
    unittest.main()
