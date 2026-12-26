import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
VIEWS = ('single', 'multi')
COUNTS = {'day-clear': 4449, 'night': 602, 'day-rain': 968}
METRICS = ('abs_rel', 'sq_rel', 'rmse', 'a1')
SIGN = (-1, -1, -1, 1)

def load_runs(path):
    runs = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as inp:
        for rec in csv.DictReader(inp):
            if rec['weather'] == 'macro':
                continue
            name = (rec['tag'], rec['mode'])
            cell = (rec['view'], rec['weather'])
            if rec['data'] != 'nu' or cell[0] not in VIEWS or cell[1] not in COUNTS:
                raise ValueError(f'Unexpected protocol in {name}, {cell}')
            if int(rec['n']) != COUNTS[cell[1]]:
                raise ValueError(f'Incorrect count for {name}, {cell}')
            if cell in runs.setdefault(name, {}):
                raise ValueError(f'Duplicate entry for {name}, {cell}')
            values = tuple((float(rec[m]) for m in METRICS))
            if not all((math.isfinite(x) and x >= 0 for x in values)) or values[-1] > 1:
                raise ValueError(f'Invalid depth metrics for {name}, {cell}')
            runs[name][cell] = values
    if not runs or any((len(run) != len(VIEWS) * len(COUNTS) for run in runs.values())):
        raise ValueError('Every candidate needs all weather groups in both input modes.')
    return runs

def compare(run, reference):
    out = {}
    for view in VIEWS:
        by_weather = []
        for group in COUNTS:
            (a, b) = (run[view, group], reference[view, group])
            if len(a) != 4 or len(b) != 4 or min(b) <= 0:
                raise ValueError('Expected four values and positive reference denominators.')
            by_weather.append(mean((s * (x - y) / y for (s, x, y) in zip(SIGN, a, b))))
        out[view] = mean(by_weather)
    out['joint'] = mean(out.values())
    return out

def rank(paths, reference):
    records = []
    seen = set()
    for path in paths:
        for (name, metrics) in load_runs(path).items():
            if name in seen:
                raise ValueError(f'Duplicate run {name}')
            seen.add(name)
            records.append(dict(tag=name[0], mode=name[1], **compare(metrics, reference)))
    return sorted(records, key=lambda r: (-r['joint'], r['tag'], r['mode']))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--best-tag', action='store_true')
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    reference = load_runs(args.reference)[args.tag, args.mode]
    ordered = rank(args.runs, reference)
    print(ordered[0]['tag'] if args.best_tag else json.dumps(ordered, allow_nan=False, indent=2))
if __name__ == '__main__':
    main()
