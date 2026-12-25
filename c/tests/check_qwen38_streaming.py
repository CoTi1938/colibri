#!/usr/bin/env python3
"""Compare two Metal qwen38 binaries on a generated, file-backed GGUF.

Use a new output directory. Each sample starts a fresh process. For example
    python3 c/tests/check_qwen38_streaming.py old/qwen38 new/qwen38 --out check

The default exercises automatic placement. It can fail with even the same
binary on both sides. The other modes isolate specific controls. No mode is
a timing benchmark or a substitute for inference with a model larger than RAM.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tempfile

import qwen38_streaming_fixture
TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from compare_logits import compare

MODE = {
    "auto": {},
    "tier": {"COLI_VK_TIER_DECODE": "1"},
    "split": {"COLI_VK_TIER_DECODE": "1", "COLI_VK_TIER_BALANCE": "0"},
    "fixed": {"COLI_VK_TIER_DECODE": "1", "COLI_VK_TIER_BALANCE": "0",
              "COLI_VK_TIER_SYNC": "1", "COLI_VK_TIER_STREAM_ROWS": "9"},
}
STEPS, VOCAB = 32, 128


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path, uncached=False):
    h = hashlib.sha256()
    with path.open("rb") as f:
        if uncached and sys.platform == "darwin":
            import fcntl
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def read_line(stream):
    line = stream.readline()
    require(line and not line.startswith(b"ERROR"), "unexpected engine response %r" % line[:160])
    return line


def response(stream, length):
    done = prof = None
    data = []
    while done is None or prof is None:
        part = read_line(stream).split()
        if not part:
            continue
        if part[0] in (b"DATA", b"ECHO"):
            n = int(part[2])
            require(0 <= n <= 65536, "bad frame length")
            frame = stream.read(n)
            require(len(frame) == n and stream.read(1) == b"\n", "short frame")
            if part[0] == b"DATA":
                data.append(struct.pack("<I", n) + frame)
        elif part[0] == b"DONE":
            done = int(part[3])
        elif part[0] == b"PROF":
            prof = int(part[2])
    require(prof == length and done == len(data) == STEPS, "prompt or generation length changed")
    return b"".join(data)


def timed_out(signum, frame):
    raise TimeoutError("engine did not complete")


def execute(binary, folder, model, name, prompt, mode):
    tag = folder / name
    env = dict(PATH=os.environ["PATH"], HOME=str(folder), SNAP=str(model), SERVE="1",
               USAGE_SAVE="0", COLI_USAGE=str(tag.with_suffix(".usage")), OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", COLI_TEMP="0", SEED="1", KV_SLOTS="1",
               Q38_MAXT=str(max(128, len(prompt)+STEPS)), Q38_MTP="0", COLI_LOOKUP="0",
               COLI_PREFIX_STORE="0", COLI_VULKAN="1", COLI_VK_CHAIN="1", COLI_METAL="0",
               COLI_VK_CHAIN_ROWS="64", COLI_VK_TIER_GB="0.022",
               DUMP=str(tag.with_suffix(".native")), **MODE[mode])
    with tag.with_suffix(".log").open("wb") as err:
        with subprocess.Popen([str(binary), "10", "8"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=err, env=env, cwd=folder) as child:
            handler = signal.signal(signal.SIGALRM, timed_out)
            signal.alarm(90)
            try:
                while b"\1\1READY\1\1" not in read_line(child.stdout):
                    pass
                child.stdin.write(b"SUBMIT 0 0 %d %d 0 1\n" % (len(prompt), STEPS) + prompt + b"\n")
                child.stdin.flush()
                frames = response(child.stdout, len(prompt))
                child.stdin.close()
                require(child.wait(timeout=15) == 0, "engine failed, see %s.log" % name)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, handler)
                if child.poll() is None:
                    child.kill()
    log = tag.with_suffix(".log").read_text(errors="replace")
    require(re.search(r"chain: [1-9]\d* forwards", log), "inactive Metal chain")
    matches = re.search(r"tier qwen38 turn: device (\d+) of (\d+).*?disk loads (\d+).*?failed (\d+).*?"
                        r"stream: (\d+) steps, (\d+) cold experts", log)
    require(matches and "on Metal" in log and "IQ2_XXS/IQ2_XXS/IQ4_NL" in log and "fmt 13 gs 32" in log,
            "missing Metal streaming path")
    gpu, total, loads, failed, chunks, cold = map(int, matches.groups())
    require(not failed and 0 < gpu <= total and loads and chunks and cold, "no mixed file-backed execution")
    latency = re.search(r"round trip (\d+) us on this device: decode steps on the (CPU|tier)", log)
    balance = re.search(r"balance: device share .*?, (\d+) rows handed to the CPU", log)
    require(bool(latency) == (mode == "auto") and bool(balance) == (mode in ("auto", "tier")),
            "unexpected placement controls")
    native = tag.with_suffix(".native")
    require(native.stat().st_size == STEPS * VOCAB * 4, "incomplete logits")
    raw = native.read_bytes()
    with tag.with_suffix(".raw").open("wb") as dest:
        for offset in range(0, len(raw), VOCAB * 4):
            dest.write(struct.pack("<I", VOCAB))
            dest.write(raw[offset:offset+VOCAB*4])
    tag.with_suffix(".frames").write_bytes(frames)
    return dict(logits=digest(tag.with_suffix(".raw")), frames=hashlib.sha256(frames).hexdigest(),
                decode=latency[2] if latency else "tier", startup_us=int(latency[1]) if latency else None,
                moved=int(balance[1]) if balance else None, gpu=gpu, routed=total, loads=loads, cold=cold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODE, default="auto")
    parser.add_argument("--wide", action="store_true", help="use expert reads above the 64 KiB direct-read cutoff")
    parser.add_argument("--prompt", type=int, default=64, choices=[64, 1024, 2048])
    args = parser.parse_args()
    binaries = {"A": args.baseline.resolve(strict=True), "B": args.candidate.resolve(strict=True)}
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    prompt = (b"A test on a very small synthetic checkpoint. " * (1 + args.prompt // 40))[:args.prompt]
    report = dict(mode=args.mode, overrides=MODE[args.mode], prompt=args.prompt, steps=STEPS, wide=args.wide,
                  binaries={k: digest(v) for k, v in binaries.items()}, runs={}, comparisons={})
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp)
        report["gguf"] = digest(qwen38_streaming_fixture.write(model, wide=args.wide), uncached=args.wide)
        subprocess.run([sys.executable, "-B", str(TOOLS/"make_edge_tiny_tokenizer.py"), str(model),
                        "--vocab-size", str(VOCAB)], check=True)
        for label in ("A1", "B1", "B2", "A2"):
            result = execute(binaries[label[0]], folder, model, label, prompt, args.mode)
            report["runs"][label] = result
            print(label, result["decode"], "CPU handoffs", result["moved"], flush=True)
    for left, right in [("A1", "A2"), ("B1", "B2"), ("A1", "B1"), ("A2", "B2")]:
        with (folder/(left+".raw")).open("rb") as a, (folder/(right+".raw")).open("rb") as b:
            diff = compare(a, b, STEPS, VOCAB)
        diff["frames_equal"] = (folder/(left+".frames")).read_bytes() == (folder/(right+".frames")).read_bytes()
        report["comparisons"][left+"-"+right] = diff
        print(left, right, "different FP32 words", diff["different_fp32"], "same frames", diff["frames_equal"])
    equal = all(not v["different_fp32"] and v["frames_equal"] for v in report["comparisons"].values())
    report["equal"] = equal
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(not equal)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)
