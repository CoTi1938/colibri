"""Small SERVE fixture for the context sweep. No accelerator or model."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import benchmark_qwen38_curve as curve


class CurveTest(unittest.TestCase):
    def test_steps(self):
        points = curve.frontiers
        self.assertEqual(list(points(4, 17, 4, 1)), [4, 8, 12, 16, 17])
        self.assertEqual(list(points(3, 10, 0, 1.5)), [3, 5, 8, 10])
        self.assertEqual(list(points(7, 7, 1, 1)), [7])
        for args in [(0, 8, 1, 1), (6, 5, 1, 1), (1, 8, 0, 1),
                     (1, 8, 1, float("nan")), (1, 8, 1, .9)]:
            with self.assertRaises(ValueError):
                list(points(*args))

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        snap = self.root / "snap"
        snap.mkdir()
        (snap / "tokenizer.json").write_text("{}")
        self.prompt = self.root / "book.txt"
        self.prompt.write_bytes(b"abcdefghijklmnop")
        self.csv = self.root / "curve.csv"
        self.engine = self.root / "serve"
        self.engine.write_text("""#!/usr/bin/env python3
import sys, time, os
stream = sys.stdin.buffer
count = 0
turn = 0
history = b""
print("EMAP ok", flush=True)
for line in stream:
    parts = line.split()
    n = int(parts[3])
    text = stream.read(n)
    assert stream.read(1) == b"\\n"
    if parts[1].startswith(b'__reset'):
        count = 0
        print("DONE reset STAT 0 0 0 0 0 0")
    else:
        assert os.environ["Q38_PREFIX_LOG"] == "2"
        print("ACCEPT curve")
        chat = parts[-1] == b"pin=1"
        if chat:
            assert os.environ["COLI_KV_PREFIX"] == os.environ["COLI_Q38_PIN_SNAP"] == "1"
            assert os.environ["Q38_MTP"] == os.environ["Q38_PREFIX_DISK"] == "0"
            assert text.startswith(history) and text.endswith(b"<|im_start|>assistant\\n<think>\\n")
            history = text
            n = (174, 1579, 1745, 2204, 5396, 5773, 6023, 6276)[turn]
            turn += 1
        else:
            assert text == b"abcdefghijklmnop"[:n]
        if os.environ.get("STOP_AFTER") == str(count):
            print("ERROR curve simulated", flush=True)
            break
        if os.environ.get("MISS"):
            count = 0
        time.sleep(.002)
        print(f"[qwen38 prefix] request=curve reused={count}/{n}", file=sys.stderr, flush=True)
        print(f"[qwen38 prefill] request=curve fresh={n-count} seconds=0.001", file=sys.stderr, flush=True)
        count = n - 2 if chat else n
        for j in range(2):
            print("DATA curve 3")
            print("abc", flush=True)
        print(f"DONE curve STAT 2 3.14 0 0 {n} 0")
        print("PROF 0")
        print("HITS 1 4 f")
    print("EMAP ok", flush=True)
""")
        helper = self.root / "prefix"
        helper.write_text("#!/usr/bin/env python3\nimport sys\nfor line in sys.stdin: print(int(line),int(line))\n")
        self.engine.chmod(0o700)
        helper.chmod(0o700)
        self.cmd = [sys.executable, curve.__file__, "--snap", snap, "--engine", self.engine,
                    "--prefix-tool", helper, "--prompt-file", self.prompt, "--out", self.csv,
                    "--ctx-start", "4", "--step-incr", "4", "--ctx-max", "15"]

    def invoke(self, *args, **env):
        import os
        return subprocess.run([*self.cmd, *args], capture_output=True, text=True, env=dict(os.environ, **env))

    def read_rows(self):
        with self.csv.open() as stream:
            return list(csv.DictReader(stream))

    def test_native_boundaries(self):
        helper = curve.ROOT / "tests" / "bench_qwen38_prefixes"
        if not helper.is_file():
            self.skipTest("build tests/bench_qwen38_prefixes first")
        tokenizer = self.root / "bpe.json"
        tokenizer.write_text(json.dumps({
            "normalizer": {"type": "NFC"},
            "model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
            "added_tokens": [],
        }))
        self.prompt.write_text("ababaa")
        self.assertEqual(curve.byte_ends(helper, tokenizer, self.prompt, [1, 2, 4]), [2, 4, 6])
        with self.assertRaises(subprocess.CalledProcessError):
            curve.byte_ends(helper, tokenizer, self.prompt, [5])

    def test_restore_and_replay(self):
        stopped = self.invoke(STOP_AFTER="8")
        self.assertNotEqual(stopped.returncode, 0)
        first = self.read_rows()
        self.assertEqual([r["context"] for r in first], ["4", "8"])
        run = self.invoke("--resume")
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = self.read_rows()
        self.assertEqual(rows[:2], first)
        self.assertEqual([int(r["reused"]) for r in rows], [0, 4, 8, 12])
        self.assertEqual([float(r["prefill_tok_s"]) for r in rows], [4000, 4000, 4000, 3000])
        self.assertEqual(self.invoke("--resume", STOP_AFTER="0").returncode, 0)
        self.assertNotEqual(self.invoke("--resume", "--gen-tokens", "5").returncode, 0)
        state = self.csv.with_suffix(".csv.resume.json")
        data = json.loads(state.read_bytes())
        data["rows"][0]["ttft_s"] = 0
        state.write_text(json.dumps(data))
        self.assertIn("damaged checkpoint", self.invoke("--resume").stderr)

    def test_independent(self):
        run = self.invoke("--independent")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([int(r["fresh"]) for r in self.read_rows()], [4, 8, 12, 15])

    def test_mixed_chat(self):
        labels, prompts = zip(*curve.qwen38_chat.prompts())
        self.assertEqual(hashlib.sha256(prompts[-1]).hexdigest(),
                         "8ddfd3558acf6f415838e106ae73f0d87e04401b90f21c2ab7c1b577285b571e")
        self.assertEqual(len(set(labels)), 8)
        self.assertTrue(all(b.startswith(a) for a, b in zip(prompts, prompts[1:])))
        self.cmd = self.cmd[:self.cmd.index("--prompt-file")] + ["--mixed-chat", "--out", self.csv]
        for invalid in [("--independent",), ("--ctx-max", "4096"), ("--ctx-alloc", "6300"),
                        ("--prompt-file", self.prompt)]:
            self.assertNotEqual(self.invoke(*invalid).returncode, 0)
        failed = self.invoke(MISS="1")
        self.assertIn("expected reuse 172/1579", failed.stderr)
        first = self.read_rows()
        self.assertEqual(len(first), 1)
        run = self.invoke("--resume")
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = self.read_rows()
        self.assertEqual(first, rows[:1])
        self.assertEqual([int(r["turn"]) for r in rows], list(range(1, 9)))
        self.assertEqual([r["task"] for r in rows], list(labels))
        self.assertEqual([int(r["fresh"]) for r in rows], [174, 1407, 168, 461, 3194, 379, 252, 255])
        self.assertEqual(self.invoke("--resume", STOP_AFTER="0").returncode, 0)

    def test_reuse_is_verified(self):
        run = self.invoke(MISS="1")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("expected reuse 4/8", run.stderr)
        self.assertEqual(len(self.read_rows()), 1)
