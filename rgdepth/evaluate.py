import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import EXTRA_ORIGINS, MODES, Student, cameras, digest, precision, read_weights, state_hash
from .score import COUNTS, METRICS

def measure(depth, shape, positions, truth, *, median_scaling=False):
    image = F.interpolate(depth, size=shape, mode='bilinear', align_corners=True)
    pred = image.flatten().index_select(0, positions)
    if median_scaling:
        pred = pred * torch.median(truth) / torch.median(pred)
    pred = pred.clamp(0.1, 80.0)
    diff = truth - pred
    ratio = torch.maximum(pred / truth, truth / pred)
    return torch.stack([(diff.abs() / truth).mean(), (diff.square() / truth).mean(), diff.square().mean().sqrt(), (ratio < 1.25).float().mean()])

class FixedInput:

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.graphs = {}

    def __call__(self, x, prev, k, night):
        if self.device == 'cpu':
            return self.model(x, prev, k, night)
        if night not in self.graphs:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            (a, b, c) = (x.clone(), prev.clone(), k.clone())
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.model(a, b, c, night)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                result = self.model(a, b, c, night)
            self.graphs[night] = (a, b, c, g, result)
        (a, b, c, g, result) = self.graphs[night]
        a.copy_(x)
        b.copy_(prev)
        c.copy_(k)
        g.replay()
        return result

def aggregate(raw, rows, slots, view, detailed=False):
    groups = {}
    for i in slots:
        row = rows[i]
        if view == 'multi' and (not row['previous']):
            continue
        if detailed:
            key = row['weather']
            if key in ('day-rain', 'night-rain'):
                groups.setdefault('rain', []).append(i)
        else:
            key = 'night' if 'night' in row['weather'] else row['weather']
        groups.setdefault(key, []).append(i)
    if not groups:
        raise RuntimeError('No scored samples')
    for (weather, indices) in groups.items():
        values = raw[indices].astype('float64')
        if not np.isfinite(values).all():
            raise FloatingPointError(weather)
        yield dict(weather=weather, n=len(indices), **dict(zip(METRICS, values.mean(0))))

@torch.no_grad()
def evaluate(args):
    precision()
    p = args.cache
    info = json.loads((p / 'index.json').read_text())
    kind = info['data'] if 'data' in info else info['dataset']
    paired = kind in ('nu', 'kt')
    view_names = ['single', 'multi'] if paired else ['single']
    for f in ('rgb.npy', 'k.npy', 'positions.i32', 'targets.f32') + (('prev.npy',) if paired else ()):
        if digest(p / f) != info['files'][f]:
            raise ValueError('Cache checksum mismatch for ' + f)
    rows = info['rows']
    rgb = np.load(p / 'rgb.npy', mmap_mode='c')
    prev = np.load(p / 'prev.npy', mmap_mode='c') if paired else None
    matrices = np.load(p / 'k.npy', mmap_mode='c')
    pix = np.memmap(p / 'positions.i32', mode='c', dtype=np.int32)
    truth = np.memmap(p / 'targets.f32', mode='c', dtype=np.float32)
    if len(truth) != len(pix) or len(rgb) != len(rows):
        raise ValueError('Incomplete cache.')
    state = read_weights(args.weights)
    checksum = state_hash(state)
    if args.expected_hash and checksum != args.expected_hash:
        raise ValueError('Checkpoint mismatch.')
    print('Student', checksum, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    student = Student(state, args.device, False, args.mode in EXTRA_ORIGINS, mode=args.mode)

    def image(bank, i):
        return (torch.from_numpy(bank[i:i + 1]).float() / 255.0).to(args.device)
    detailed = []
    predictions = []
    aligned_rows = []
    report_median = getattr(args, 'report_median', False)
    for view in view_names:
        student.multi = view == 'multi'
        forward = FixedInput(student, args.device)
        raw = np.full((len(rows), 4), np.nan, dtype=np.float32)
        aligned = np.full_like(raw, np.nan) if report_median else None
        params = {}
        for (i, row) in enumerate(rows):
            if student.multi and (not row.get('previous')):
                continue
            now = image(rgb, i)
            previous = image(prev, i) if student.multi else now
            sig = matrices[i].tobytes()
            if sig not in params:
                params[sig] = cameras(torch.from_numpy(matrices[i, :2]).to(args.device), 320, 576)
            depth = forward(now, previous, params[sig], 'night' in row['weather'])
            ix = slice(row['start'], row['start'] + row['count'])
            points = torch.from_numpy(pix[ix]).to(device=args.device, dtype=torch.long)
            gt = torch.from_numpy(truth[ix]).to(args.device)
            raw[i] = measure(depth, row['shape'], points, gt).cpu().numpy()
            if report_median:
                aligned[i] = measure(depth, row['shape'], points, gt, median_scaling=True).cpu().numpy()
            if (i + 1) % 500 == 0:
                print(view, i + 1, len(rows), flush=True)
        del forward
        np.save(args.output / (view + '.npy'), raw)
        if report_median:
            np.save(args.output / (view + '_median.npy'), aligned)
            for g in aggregate(aligned, rows, info['indices'], view):
                aligned_rows.append(dict(tag=args.tag, mode=args.mode, data=kind, view=view, scale='gt_median', **g))
        groups = list(aggregate(raw, rows, info['indices'], view))
        if kind == 'nu' and {g['weather']: g['n'] for g in groups} != COUNTS:
            raise RuntimeError('Incomplete nuScenes evaluation')
        if kind == 'nu':
            detail = list(aggregate(raw, rows, info['indices'], view, detailed=True))
            if {g['weather']: g['n'] for g in detail} != {'day-clear': 4449, 'day-rain': 968, 'night-rain': 120, 'night-clear': 482, 'rain': 1088}:
                raise RuntimeError('Use unmerged weather labels in the validation manifest.')
            for g in detail:
                detailed.append(dict(tag=args.tag, mode=args.mode, data=kind, view=view, **g))
        for g in groups:
            predictions.append(dict(tag=args.tag, mode=args.mode, data=kind, view=view, **g))
    with (args.output / 'accuracy.csv').open('x', newline='') as out:
        table = csv.DictWriter(out, fieldnames=predictions[0].keys())
        table.writeheader()
        table.writerows(predictions)
    if report_median:
        with (args.output / 'accuracy_median.csv').open('x', newline='') as dst:
            table = csv.DictWriter(dst, fieldnames=aligned_rows[0].keys())
            table.writeheader()
            table.writerows(aligned_rows)
    if detailed:
        with (args.output / 'weather_detail.csv').open('x', newline='') as dst:
            table = csv.DictWriter(dst, fieldnames=detailed[0].keys())
            table.writeheader()
            table.writerows(detailed)
    proof = dict(weights=checksum, cache=digest(p / 'index.json'), tag=args.tag, mode=args.mode, device=args.device, pp=True, torch=torch.__version__, files={f.name: digest(f) for f in args.output.iterdir()})
    if report_median:
        proof['additional_scale'] = 'per-image ground-truth median'
    (args.output / 'done.json').write_text(json.dumps(proof, indent=2))

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--weights', type=Path, required=True)
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--tag', required=True)
    cli.add_argument('--mode', choices=MODES, required=True)
    cli.add_argument('--expected-hash')
    cli.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    cli.add_argument('--report-median', action='store_true', help='Also write per-image GT median aligned metrics to accuracy_median.csv')
    evaluate(cli.parse_args())
if __name__ == '__main__':
    main()
