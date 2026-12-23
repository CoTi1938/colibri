"""Start and close a tiny server without a request to isolate expert history I/O."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

C = Path(__file__).resolve().parents[1]
ENGINE = C / ("qwen38.exe" if os.name == "nt" else "qwen38")
TINY = C / "qwen38_tiny"
# Same model identity and dimensions as the BF16 fixture.
HEADER = "-1 4 4\n-2 1 2546085765\n"
OLD = HEADER + "0 0 300000\n1 2 100000\n"


class HistoryFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.snap = Path(tmp.name) / "snap"
        shutil.copytree(TINY, self.snap, ignore=shutil.ignore_patterns(".coli*"))
        config = json.loads((self.snap / "config.json").read_text())
        if not (self.snap / "tokenizer.json").exists():
            subprocess.run([sys.executable, C / "tools/make_edge_tiny_tokenizer.py",
                            "--vocab-size", str(config["vocab_size"]), self.snap],
                           check=True, stdout=subprocess.PIPE, timeout=30)
        self.old = self.snap / ".coli_usage"
        self.decode = self.snap / ".coli_usage.decode"

    def start(self, **settings):
        env = {k: v for k, v in os.environ.items() if k in
               ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")}
        env.update(SNAP=str(self.snap), SERVE="1", OMP_NUM_THREADS="2", COLI_PREFIX_STORE="0")
        env.update(settings)
        run = subprocess.run([ENGINE, "1", "8"], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=30, cwd=self.snap.parent, env=env)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("READY", run.stdout)

    def test_strict_cpu_start(self):
        # Linux may re-exec after setting OMP_PLACES and OMP_PROC_BIND.
        # These are also valid when the caller provides them explicitly.
        self.start(COLI_ENV_STRICT="1", COLI_CUDA_ROUTE_FAST="1")
        self.start(COLI_ENV_STRICT="1", COLI_CUDA_ROUTE_FAST="0",
                   OMP_PLACES="cores", OMP_PROC_BIND="close")

    def test_empty_start(self):
        self.start()
        self.assertEqual(self.decode.read_bytes(), b"")
        self.assertFalse(self.old.exists())

    def test_migrate_once(self):
        self.old.write_text(OLD)
        self.start()
        self.assertEqual(self.old.read_text(), OLD)
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 75000\n1 2 25000\n")
        self.old.write_text(HEADER + "0 1 30\n")
        self.start(Q38_HIST_START="8")
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 75000\n1 2 25000\n")

    def test_default_weight_at_integer_boundary(self):
        # Both scaled counts are integers. Rounding up a division result
        # just above an integer adds a selection that was never requested.
        self.old.write_text(HEADER + "0 0 117000\n1 2 39000\n")
        self.start()
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 75000\n1 2 25000\n")

    def test_custom_weight(self):
        self.old.write_text(HEADER + "0 0 24\n1 2 8\n")
        self.start(Q38_HIST_PROMPT="0", Q38_HIST_START="8")
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 6\n1 2 2\n")

    def test_custom_weight_at_integer_boundary(self):
        self.old.write_text(OLD)
        self.start(Q38_HIST_PROMPT="0", Q38_HIST_START="8")
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 6\n1 2 2\n")

    def test_maximum_integer_weight(self):
        # Both inputs and the requested weight fill 32 bits. The sum does not.
        self.old.write_text(HEADER + "0 0 4294967295\n1 2 4294967295\n")
        self.start(Q38_HIST_START="4294967295")
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 2147483648\n1 2 2147483648\n")

    def test_fractional_weight(self):
        self.old.write_text(HEADER + "0 0 9\n1 2 1\n")
        self.start(Q38_HIST_START="4.5")
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 5\n1 2 1\n")

    def test_zero_disables_scaling(self):
        self.old.write_text(OLD)
        self.start(Q38_HIST_START="0")
        self.assertEqual(self.decode.read_text(), OLD)

    def test_nonintegral_quota_keeps_the_small_expert(self):
        self.old.write_text(HEADER + "0 0 399999\n1 2 1\n")
        self.start(Q38_HIST_START="8")
        self.assertEqual(self.decode.read_text(), HEADER + "0 0 8\n1 2 1\n")

    def test_smaller_history_is_not_inflated(self):
        self.old.write_text(HEADER + "0 0 3\n1 2 1\n")
        self.start()
        self.assertEqual(self.decode.read_text(), self.old.read_text())

    def test_prompt_opt_in(self):
        self.old.write_text(OLD)
        self.start(Q38_HIST_PROMPT="1")
        self.assertEqual(self.old.read_text(), OLD)
        self.assertFalse(self.decode.exists())

    def test_explicit_path(self):
        self.old.write_text(OLD)
        custom = self.snap / "custom"
        self.start(COLI_USAGE=str(custom))
        self.assertEqual(custom.read_bytes(), b"")
        self.assertFalse(self.decode.exists())
        self.assertEqual(self.old.read_text(), OLD)

    def test_start_profile_precedes_legacy_history(self):
        self.old.write_text(OLD)
        seed = self.snap / "seed"
        seed.write_text(HEADER + "1 0 15\n")
        self.start(COLI_USAGE_START=str(seed))
        self.assertEqual(self.decode.read_text(), seed.read_text())
        self.assertEqual(self.old.read_text(), OLD)

    def test_read_only(self):
        self.old.write_text(OLD)
        self.start(USAGE_SAVE="0")
        self.assertFalse(self.decode.exists())
        self.assertEqual(self.old.read_text(), OLD)

    def test_incompatible_dimensions(self):
        self.old.write_text("-1 1 512\n0 0 500\n")
        self.start()
        self.assertEqual(self.decode.read_bytes(), b"")
        self.assertEqual(self.old.read_text(), "-1 1 512\n0 0 500\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
