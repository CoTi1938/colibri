#!/usr/bin/env python3
"""Measure a Qwen3.8 context curve or an eight-turn conversation with KV reuse.

Build the engine and tests/bench_qwen38_prefixes in c/. Use the same SNAP,
GGUF and CUDA environment as for serving. Each reported row checks the
actual prefix length. Generation after a step is never part of the text.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import qwen38_chat
    from .benchmark_process import close_engine
else:
    import qwen38_chat
    from benchmark_process import close_engine

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("context", "reused", "fresh", "prefill_s", "prefill_tok_s", "ttft_s",
          "generated", "decode_tok_s", "total_s", "answer_sha256")


def frontiers(start, end, increment, multiplier):
    if start < 1 or end < start or not math.isfinite(multiplier) or multiplier < 1:
        raise ValueError("invalid context range or multiplier")
    if multiplier == 1 and increment <= 0:
        raise ValueError("a linear step must be positive")
    pos = start
    while True:
        yield pos
        if pos == end:
            break
        if multiplier == 1:
            pos = min(end, pos + increment)
        elif multiplier >= end / pos:
            pos = end
        else:
            pos = min(end, max(pos + 1, math.ceil(pos * multiplier)))


def byte_ends(tool, tokenizer, source, steps):
    cmd = [tool, tokenizer, source]
    result = subprocess.run(cmd, check=True, input="".join(f"{n}\n" for n in steps),
                            text=True, stdout=subprocess.PIPE)
    cuts = [tuple(map(int, row.split())) for row in result.stdout.splitlines()]
    if [n for n, _ in cuts] != steps:
        raise ValueError("prefix helper returned the wrong lengths")
    ends = [size for _, size in cuts]
    if not ends or any(a >= b for a, b in zip([0] + ends, ends)) or ends[-1] > source.stat().st_size:
        raise ValueError("invalid prefix byte boundaries")
    return ends


def disk_io(pid):
    proc = Path("/proc") / str(pid)
    raw = dict(line.split(":") for line in (proc / "io").read_text().splitlines())
    stats = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    return int(raw["read_bytes"]), int(raw["write_bytes"]), int(stats[9])


def read_header(stream):
    line = stream.readline()
    if not line or line.startswith(b"ERROR"):
        raise RuntimeError(f"engine error or EOF {line[:160]!r}")
    return line.split()


def measure(engine, log, prompt, context, previous, limit, resident, pin=False):
    flags = " pin=1" if pin else ""
    frame = f"SUBMIT curve 0 {len(prompt)} {limit} 0 1{flags}\n".encode() + prompt + b"\n"
    pos = log.tell()
    if resident:
        before = disk_io(engine.pid)
    start = time.perf_counter()
    engine.stdin.write(frame)
    engine.stdin.flush()
    reply = hashlib.sha256()
    stamps = []
    done = None
    while True:
        header = read_header(engine.stdout)
        now = time.perf_counter()
        if header[:2] == [b"ACCEPT", b"curve"] and done is None:
            continue
        if header[:2] == [b"DATA", b"curve"] and done is None:
            stamps.append(now)
            size = int(header[2])
            if not 0 <= size <= 1 << 20:
                raise ValueError("invalid DATA length")
            data = engine.stdout.read(size)
            if len(data) != size or engine.stdout.read(1) != b"\n":
                raise ValueError("truncated DATA")
            reply.update(data)
        elif header[:3] == [b"DONE", b"curve", b"STAT"] and done is None:
            done = now
            if int(header[7]) != context or int(header[3]) != len(stamps) or len(stamps) > limit:
                raise ValueError(f"unexpected token counts at {context}")
        elif header[:1] == [b"EMAP"] and done is not None:
            break
        elif not header or header[0] not in (b"PROF", b"HITS", b"HITL"):
            raise ValueError(f"unexpected engine response {header[:2]}")
    if resident and disk_io(engine.pid) != before:
        raise RuntimeError(f"disk I/O or major page fault at {context}")
    end = log.tell()
    log.seek(pos)
    trace = log.read(end - pos)
    prefix = re.findall(rb"^\[qwen38 prefix\] request=curve reused=(\d+)/(\d+)$", trace, re.M)
    timing = re.findall(rb"^\[qwen38 prefill\] request=curve fresh=(\d+) seconds=([.0-9]+)$", trace, re.M)
    if len(prefix) != 1 or tuple(map(int, prefix[0])) != (previous, context):
        raise ValueError(f"expected reuse {previous}/{context}, got {prefix}")
    fresh = context - previous
    if len(timing) != 1 or int(timing[0][0]) != fresh:
        raise ValueError(f"missing or incorrect prefill timing at {context}. Rebuild qwen38.")
    elapsed = float(timing[0][1])
    if not 0 < elapsed <= done - start:
        raise ValueError("invalid prefill time")
    rate = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else None
    return dict(context=context, reused=previous, fresh=fresh, prefill_s=elapsed,
                prefill_tok_s=fresh / elapsed, ttft_s=stamps[0] - start if stamps else None,
                generated=len(stamps), decode_tok_s=rate, total_s=done - start,
                answer_sha256=reply.hexdigest())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def save(path, state, scope, rows):
    output = io.StringIO()
    fields = ("turn", "task") + FIELDS if rows and "turn" in rows[0] else FIELDS
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    raw = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    checkpoint = dict(scope=scope, sha256=hashlib.sha256(raw).hexdigest(), rows=rows)
    atomic(state, json.dumps(checkpoint, sort_keys=True).encode())
    atomic(path, output.getvalue().encode())


def restore(state, scope, steps):
    record = json.loads(state.read_bytes())
    rows = record["rows"]
    raw = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    if (record["scope"] != scope or hashlib.sha256(raw).hexdigest() != record["sha256"]
            or [r["context"] for r in rows] != steps[:len(rows)]):
        raise ValueError("incompatible or damaged checkpoint")
    return rows


def run(args):
    if args.mixed_chat:
        steps = list(qwen38_chat.CONTEXTS)
    else:
        steps = list(frontiers(args.ctx_start, args.ctx_max, args.step_incr, args.step_mul))
    alloc = args.ctx_alloc or steps[-1] + args.gen_tokens + 1
    if args.gen_tokens < 1 or alloc < steps[-1] + args.gen_tokens:
        raise ValueError("allow at least one generated token and room for the entire reply")
    if args.require_resident and not sys.platform.startswith("linux"):
        raise ValueError("--require-resident uses Linux process I/O counters")
    if args.cache_per_layer < 1:
        raise ValueError("use a positive cache size")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = args.out.with_suffix(args.out.suffix + ".resume.json")
    if (state.exists() or args.out.exists()) and not (args.resume and state.is_file()):
        raise ValueError("output exists. Choose a new --out or use --resume with its checkpoint")
    snap = args.snap.resolve()
    tokenizer = snap / "tokenizer.json"
    if args.mixed_chat:
        tasks, prompts = zip(*qwen38_chat.prompts())
        text = prompts[-1]
        if len(steps) != len(prompts) or not all(text.startswith(p) for p in prompts):
            raise ValueError("inconsistent mixed chat history")
        cuts = [len(p) for p in prompts]
    else:
        cuts = byte_ends(args.prefix_tool, tokenizer, args.prompt_file, steps)
        text = args.prompt_file.read_bytes()
    env = dict(os.environ, SNAP=str(snap), TOK=str(tokenizer), SERVE="1", KV_SLOTS="1",
               COLI_KV_PREFIX="1" if not args.independent else "0",
               Q38_PREFIX_LOG="2", COLI_PREFIX_STORE="0", Q38_PREFIX_DISK="0",
               USAGE_SAVE="0", COLI_HITS_LIVE="0", Q38_MAXT=str(alloc), SEED="1")
    if args.mixed_chat:
        env.update(COLI_Q38_PIN_SNAP="1", Q38_MTP="0", Q38_DIRECT="0")
    for key in ("Q38_FORCE_IDS", "COLI_LOOKUP_FORCE", "Q38_MTP_FORCE"):
        env.pop(key, None)
    # Store only hashes of local paths, options and model metadata.
    model = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(snap.iterdir()) if f.is_file()]
    options = {k: v for k, v in env.items()
               if k.startswith(("COLI_", "Q38_", "CUDA_", "OMP_", "GQ_", "GGUF", "RAM_GB"))}
    inputs = [digest(args.engine), digest(tokenizer), str(snap), model, options, steps, cuts,
              args.cache_per_layer, args.gen_tokens, args.require_resident, hashlib.sha256(text).hexdigest()]
    if args.mixed_chat:
        inputs.extend([tasks, qwen38_chat.REUSED])
    scope = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    rows = restore(state, scope, steps) if state.exists() else []
    if len(rows) == len(steps):
        save(args.out, state, scope, rows)
        return
    scratch = "/dev/shm" if Path("/dev/shm").is_dir() else None
    with tempfile.TemporaryFile(dir=scratch, buffering=0) as log:
        proc = subprocess.Popen([args.engine.resolve(), str(args.cache_per_layer), "8"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        try:
            while read_header(proc.stdout)[:1] != [b"EMAP"]:
                pass
            for index, (n, end) in enumerate(zip(steps, cuts)):
                if index and args.independent:
                    proc.stdin.write(b"SUBMIT __reset_keepenv_curve 0 1 1 0 1\n-\n")
                    proc.stdin.flush()
                    while read_header(proc.stdout)[:1] != [b"EMAP"]:
                        pass
                if index < len(rows) and args.independent:
                    continue
                prev = steps[index - 1] if index and not args.independent else 0
                if args.mixed_chat:
                    prev = qwen38_chat.REUSED[index]
                row = measure(proc, log, text[:end], n, prev, args.gen_tokens,
                              args.require_resident, pin=args.mixed_chat)
                if args.mixed_chat:
                    row.update(turn=index + 1, task=tasks[index])
                if index < len(rows):
                    # A new worker has no KV memory. Replay only to rebuild it.
                    for key in ("generated", "reused", "answer_sha256"):
                        if row[key] != rows[index][key]:
                            raise ValueError(f"replay changed {key} at {n}")
                    continue
                rows.append(row)
                save(args.out, state, scope, rows)
                print(json.dumps(row), flush=True)
        except Exception:
            log.seek(max(0, log.tell() - 1500))
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            close_engine(proc)
            proc.stdout.close()
        if proc.returncode:
            raise RuntimeError(f"engine exited with status {proc.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "qwen38")
    parser.add_argument("--prefix-tool", type=Path, default=ROOT / "tests/bench_qwen38_prefixes")
    parser.add_argument("--snap", type=Path, default=os.environ.get("SNAP"), required=not os.environ.get("SNAP"))
    workload = parser.add_mutually_exclusive_group(required=True)
    workload.add_argument("--prompt-file", type=Path)
    workload.add_argument("--mixed-chat", action="store_true", help="replay eight fixed turns with prefix caching")
    parser.add_argument("--ctx-start", type=int)
    parser.add_argument("--ctx-max", type=int)
    parser.add_argument("--ctx-alloc", type=int, help="fixed capacity, including room for generation")
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--step-incr", type=int)
    step.add_argument("--step-mul", type=float)
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--cache-per-layer", type=int, default=1)
    parser.add_argument("--independent", action="store_true", help="reset between prefixes")
    parser.add_argument("--require-resident", action="store_true", help="reject storage I/O and major faults")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="keep completed rows and rebuild KV if necessary")
    args = parser.parse_args()
    defaults = dict(ctx_start=2048, ctx_max=65536, step_incr=2048, step_mul=1.0)
    if args.mixed_chat and (args.independent or any(getattr(args, k) is not None for k in defaults)):
        parser.error("--mixed-chat uses fixed turns with cache. Omit --independent and curve range options.")
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
