"""Recheck the public Colibri Qwen3.8 experiment records with the Python standard library."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import statistics

HERE = Path(__file__).resolve().parent
DATA = HERE / '16-qwen38-flash'


def check(ok, *msg):
    if not ok:
        raise ValueError(' '.join(map(str, msg)))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding='utf-8', newline='') as fh:
        yield from csv.DictReader(fh, delimiter='\t')


def inventory():
    entries = {}
    for line in (HERE / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        h, name = line.split('  ', 1)
        p = HERE / name
        check(name not in entries and p.resolve() == p and HERE in p.parents, 'path', name)
        check(digest(p) == h, 'checksum', name)
        entries[name] = h
    check('16-qwen38-flash/manifest.json' in entries and 'integration.json' in entries, 'index')
    return len(entries)


def vectors():
    groups = read(DATA / 'protocols.json')
    matrix = {int(r['case']): r for r in rows(DATA / 'matrix.tsv')}
    check(set(matrix) == set(range(1, 606)), 'case IDs')
    check(len(groups) == 125, 'groups')
    counts = Counter(r['category'] for r in matrix.values())
    check(counts == dict(original_reference=335, reference_archived_same=20,
                         reference_shared=136, reference_mapped=24, reference_mixed=90), counts)
    check(Counter(r['B_path'] for r in matrix.values()) == dict(flash=570, paged=35), 'paths')
    check(sum(r['A_reuse'] == r['B_reuse'] for r in matrix.values()) == 419, 'reuse')
    check(Counter(r['B_io'] for r in matrix.values()) == dict(clear=246, unknown=359), 'I/O')
    hashes = {}
    for r in rows(DATA / 'hashes.tsv'):
        g, n = r['group'], int(r['case'])
        check((g, n) not in hashes and g in groups, g, n)
        hashes[g, n] = r
        for field in ('text', 'ids', 'fp32'):
            check(re.fullmatch(r'[0-9a-f]{64}', r['A_' + field]) and
                  r['A_' + field] == r['B_' + field], g, n, field)
        for side in 'AB':
            a = groups[g][side]
            check(a['log'] == r[side + '_log'] and a['binary'] == r[side + '_binary'], g, side)
            check('Q38_FORCE_IDS' not in a['settings'] and a['settings']['COLI_LOOKUP'] == '0', g)
        if n:
            m = matrix[n]
            check(m['group'] == g and m['protocol'] == groups[g]['protocol'], g, n)
            check(m['frame_sha256'] == r['frame_sha256'] and m['profile'] == r['profile'], n)
            check(groups[g]['order'][int(m['position'])] == n, g, n)
            check(m['matched'] == r['steps'] == '128', n)
        else:
            check(r['steps'] == '16' and groups[g]['order'][0] == 0, 'warm-up', g)
    check(len(hashes) == 730 and len({r['A_log'] for r in hashes.values()}) == 116, 'references')
    check(len({r['B_binary'] for r in hashes.values()}) == 1, 'candidate binaries')
    seq = defaultdict(hashlib.sha256)
    seen = Counter()
    for profile in range(1, 32):
        for r in rows(DATA / 'vectors' / ('%02d.tsv' % profile)):
            key = r['group'], int(r['case'])
            seen[key] += 1
            check(int(hashes[key]['profile']) == profile and int(r['step']) == seen[key], key)
            check(r['A_fp32'] == r['B_fp32'] and len(r['A_fp32']) == 64, key, r['step'])
            seq[key].update(bytes.fromhex(r['A_fp32']))
    check(set(seen) == set(hashes), 'vector coverage')
    for key, h in hashes.items():
        check(seen[key] == int(h['steps']) and seq[key].hexdigest() == h['A_fp32'], key)
    printed = [s.split() for s in (DATA / 'correctness.txt').read_text(encoding='utf-8').splitlines()
               if re.match(r'^\d{4} ', s)]
    check(len(printed) == 605, 'human-readable summary')
    for i, (n, k, v, t) in enumerate(printed, 1):
        row = hashes[matrix[i]['group'], i]
        check(int(n) == i and k == '128' and v == row['A_fp32'] and t == row['A_text'], i)
    check(sum(v for (_, n), v in seen.items() if n) == 77440 and sum(seen.values()) == 79440, 'steps')
    other = read(DATA / 'other-runs.json')
    check(len(other['differences']) == 11 and len(other['interrupted_groups']) == 4, 'controls')
    print('605 requests, 77,440 matching vector pairs and 125 separate warm-ups')
    return matrix


def close(x, y):
    return x == y or (x is not None and y is not None and math.isclose(x, y, abs_tol=0.000002))


def timing(matrix):
    idx = read(DATA / 'manifest.json')
    check(idx['validator_compatible'] is False, 'performance gate')
    starts = {(r['batch'], int(r['position'])): r for r in rows(DATA / 'starts.tsv')}
    check(len(starts) == 72, 'starts')
    totals = Counter()
    caps = Counter()
    outcomes = Counter()
    same = []
    records = {}
    for i, entry in enumerate(idx['workloads'], 1):
        mf = DATA / 'manifests' / ('%02d.json' % i)
        sp = DATA / 'samples' / ('%02d.json' % i)
        check(mf == DATA / entry['record'] and digest(mf) == entry['sha256'], mf)
        d = read(mf)
        check(entry['sample'] == d['evidence'] and sp == DATA / d['evidence']['path'], sp)
        check(digest(sp) == d['evidence']['sha256'] and not d['validator_compatible'], sp)
        rec = read(sp)
        check(i == entry['number'] == d['number'] == rec['number'], i)
        check(rec['prompt_hash'] == d['prompt_hash'] and rec['quant'] == d['model'], i)
        check(d['request_order'][rec['request_index']] == i, i)
        check(not rec['window'] or rec['window'] - 128 == rec['input_tokens'], i, 'length')
        rr = rec['runs']
        check(''.join(r['arm'] for r in rr) == 'ABBA' and len(rr) == 4, i)
        records[i] = rec
        caps[rec['vram_GB'], rec['ram_GB']] += 1
        for j, r in enumerate(rr):
            launch = starts[rec['batch'], j]
            check(r['position'] == j and r['source_result_sha256'] == launch['result_sha256'], i, j)
            check(r['arm'] == ('A' if launch['side'] == 'flash' else 'B'), i, j)
            check(d['arms'][r['arm']]['build']['sha256'] == launch['process_binary'], i, j)
            totals[r['status'], r['cause']] += 1
            if r['status'] != 'OK':
                check(r['decode'] is None and r['total'] is None, i, j, 'incomplete')
                continue
            events = r['events']
            check(len(events) == r['generated'] == 128 and all(b > 0 for t, b in events), i, j)
            check(close(r['ttft'], events[0][0] / 1e6), i, j, 'TTFT')
            check(close(r['total'], (r['done'] - r['submit']) / 1e6), i, j, 'total')
            check(close(r['decode'], 127e9 / (events[-1][0] - events[0][0])), i, j, 'decode')
            check(r['fresh'] + r['reuse'] == rec['input_tokens'], i, j, 'tokens')
        check(rr[0]['answer'] == rr[3]['answer'] and rr[0]['status'] == rr[3]['status'] == 'OK', i)
        for arm in 'AB':
            pair = [r for r in rr if r['arm'] == arm and r['status'] == 'OK']
            for name, val in d['arms'][arm]['metrics'].items():
                nums = [r[name] for r in pair if r[name] is not None]
                expected = None
                if len(nums) == 2:
                    expected = min(nums) if name in ('ram_free', 'vram_free') else statistics.mean(nums)
                check(close(expected, val), i, arm, name)
        check(rr[1]['status'] == rr[2]['status'] and rr[1]['cause'] == rr[2]['cause'], i)
        complete = all(r['status'] == 'OK' for r in rr)
        check(d['complete'] == complete, i)
        if complete:
            outcome = 'RAM volume' if any(r['read'] for r in rr) else 'complete'
            eq = len({r['answer'] for r in rr}) == 1
            if eq:
                same.append((i, outcome))
            check(d['same_output'] == eq, i)
        elif rr[1]['status'] == 'LIMIT_CUDA':
            outcome = 'CUDA unavailable'
        else:
            outcome = {'TTFT': 'TTFT stop', 'MODEL_READ': 'read stop'}[rr[1]['cause']]
        check(outcome == d['dev_outcome'], i, outcome)
        outcomes[outcome] += 1
    check(len(caps) == 8 and set(caps.values()) == {10}, caps)
    check(outcomes == {'complete': 10, 'RAM volume': 15, 'read stop': 25,
                        'TTFT stop': 20, 'CUDA unavailable': 10}, outcomes)
    check(len(same) == 5 and [i for i, k in same if k == 'complete'] == [12], same)
    check(sum(totals.values()) == 320 and totals['OK', None] == 210, 'timing counts')
    paired = list(rows(DATA / 'cross-check.tsv'))
    check(len(paired) == 23, 'input overlap')
    for r in paired:
        v = records[int(r['workload'])]
        m = matrix[int(r['matrix_id'])]
        check(r['frame_sha256'] == m['frame_sha256'] == v['prompt_hash'], 'frame', r['workload'])
    print('80 inputs, 320 timing slots and 25 complete pairs across eight memory profiles')


def tests():
    commands = list(rows(HERE / 'host/commands.tsv'))
    check(len(commands) == 263 and all(t['exit'] == '0' for t in commands), 'host commands')
    check(sum(int(t['skip_events']) for t in commands) == 5, 'skips')
    chain = list(rows(HERE / 'cuda/chain.tsv'))
    runtime = (HERE / 'cuda/test-chain-study.txt').read_text(encoding='utf-8').splitlines()
    check(len(chain) == 1153 and len(set(t['executable'] for t in chain)) == 6, 'chain coverage')
    check(all(t['check'] in runtime[int(t['line']) - 1] for t in chain), 'chain log')
    revisions = read(HERE / 'integration.json')['review']
    parent = revisions['base']
    for i, rev in enumerate(revisions['steps'], 1):
        check(rev['number'] == i and rev['parent'] == parent, 'order', i)
        check({r['commit'] for r in commands if int(r['step']) == i} == {rev['commit']}, 'revision', i)
        parent = rev['commit']
    check(i == 20 and parent == revisions['tip'], 'tip')
    print('20 review steps, 263 command records and 1,153 CUDA chain checks')


if __name__ == '__main__':
    print(inventory(), 'file digests checked')
    timing(vectors())
    tests()
