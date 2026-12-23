"""Verify the displayed GitHub tables from the published client samples."""
from pathlib import Path
import json
import re
import statistics

ROOT = Path(__file__).resolve().parent / '16-qwen38-flash'


def want(ok, *msg):
    if not ok:
        raise ValueError(' '.join(map(str, msg)))


def numbers(raw):
    return [float(p.replace(',', '').replace('−', '-').replace('%', '')) for p in raw.split(' → ')]


def close(raw, target, places=2):
    vals = numbers(raw)
    want(len(vals) == len(target) and all(abs(x-y) <= 0.50001 * 10**(-places) for x, y in zip(vals, target)),
         'cell mismatch', raw, target)


def extract(page):
    text = (ROOT / page).read_text(encoding='utf-8')
    want('same text' not in text.lower(), page, 'column')
    data = {}
    groups = []
    for line in text.splitlines():
        if line.startswith('### '):
            title = line[4:]
        if not line.startswith('|'):
            continue
        row = [k.strip() for k in line[1:-1].split('|')]
        if row[0] == 'Workload':
            columns = len(row)
            groups.append(title)
            want(columns <= 5, page, title)
        want(len(row) == columns, page, line)
        item = re.search(r'\]\(samples/(\d+)\.json\)', line)
        if item:
            number = int(item[1])
            want(number not in data, page, number)
            data[number] = (title, row)
    want(set(data) == set(range(1, 81)), page, 'coverage')
    return data


def main():
    pages = [extract(p + '.md') for p in ('base', 'latency', 'memory', 'prefill', 'manifests')]
    pre, gen = [], []
    counts = [0, 0, 0]
    for i in range(1, 81):
        sample = json.loads((ROOT / ('samples/%02d.json' % i)).read_text(encoding='utf-8'))
        rows = [page[i][1] for page in pages]
        budget = '%s + %s GB · %s' % (sample['vram_GB'], sample['ram_GB'], sample['quant'])
        want(all(page[i][0].startswith(budget) for page in pages), i, 'profile')
        t, lat, mem, pp, idx = rows
        want(len({r[0] for r in rows[:4]}) == 1, i, 'workload')
        want('manifests/%02d.json' % i in idx[1], i, 'record')
        if sample['window']:
            want(sample['input_tokens'] == sample['window'] - 128, i, 'context')
            want(format(sample['input_tokens'], ',') in t[0], i, 'token count')
        runs = sample['runs']
        flash = [runs[0], runs[3]]
        dev = [runs[1], runs[2]]
        want(all(z['arm'] == 'A' and z['status'] == 'OK' for z in flash), i, 'Flash')
        want(all(z['arm'] == 'B' for z in dev), i, 'dev')
        both = all(z['status'] == 'OK' for z in dev)
        io = any(z['read'] for z in runs)
        want(('4/4' if both else '2/4') in idx[2], i, 'sample count')
        group = [dev, flash] if both else [flash]
        rates = [statistics.mean(sample['input_tokens'] * 1e9 / (x['first_text'] - x['submit'])
                                 for x in pair) for pair in group]
        decode = [statistics.mean((x['generated']-1) * 1e9 /
                                  (x['events'][-1][0] - x['events'][0][0]) for x in pair) for pair in group]
        ttft = [statistics.mean((x['first_text'] - x['submit']) / 1e6 for x in pair) for pair in group]
        total = [statistics.mean((x['done'] - x['submit']) / 1e6 for x in pair) for pair in group]
        ram = [min(x['ram_free'] for x in pair) for pair in group]
        vram = [min(x['vram_free'] for x in pair) for pair in group]
        fresh = [statistics.mean(x['prefill'] for x in pair) for pair in group]
        close(t[1], rates)
        close(mem[1], ram, 3)
        close(mem[3 if both else 2], vram, 3)
        close(pp[2], fresh)
        close(pp[-1], [statistics.mean(x['prefill_engine'] for x in flash)])
        if both:
            close(lat[1], ttft)
            close(mem[2], [ram[1] - ram[0]], 3)
            close(mem[4], [vram[1] - vram[0]], 3)
            if not io:
                counts[0] += 1
                want(len({z['reuse'] for z in runs}) == 1 and not any(z['prior_stop'] for z in runs), i)
                close(t[3], decode)
                close(lat[3], total)
                for cell, metric in [(t[2], rates), (t[4], decode), (lat[2], ttft), (lat[4], total), (pp[3], fresh)]:
                    close(cell, [100 * (metric[1] / metric[0] - 1)])
                pre.append(100 * (rates[1] / rates[0] - 1))
                gen.append(100 * (decode[1] / decode[0] - 1))
            else:
                counts[1] += 1
                close(t[2], decode)
                close(lat[2], total)
                amount = statistics.mean(z['volume_bytes'] for z in dev) / 1048576
                close(t[3], [amount])
                close(lat[3], [amount])
                want(all(z['read'] for z in dev) and not any(z['read'] for z in flash), i)
                want(not any('%' in s for row in rows for s in row), i, 'I/O comparison')
        else:
            counts[2] += 1
            close(t[2], decode)
            close(t[3], ttft)
            close(t[4], total)
            close(lat[1], [flash[0]['ttft']])
            close(lat[2], [flash[1]['ttft']])
            close(lat[3], ttft)
            close(lat[4], total)
            reason = 'No CUDA' if dev[0]['status'] == 'LIMIT_CUDA' else {
                'MODEL_READ': 'DISCO · stopped', 'TTFT': 'TTFT stop'}[dev[0]['cause']]
            want(all(page[i][0].endswith(reason) for page in pages[:4]), i, reason)
            want(not any('%' in s or '→' in s for row in rows for s in row), i, 'partial pair')
    want(counts == [10, 15, 55], counts)
    rendered = (ROOT / 'base.md').read_text(encoding='utf-8')
    for values in (pre, gen):
        want(('%+.2f%%' % statistics.median(values)).replace('-', '−') in rendered, 'median')
    print('80 inputs in each of five tables, 10 read-free pairs, 15 with I/O and 55 Flash-only results')


if __name__ == '__main__':
    main()
