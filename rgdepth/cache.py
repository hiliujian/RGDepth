import argparse
from contextlib import ExitStack
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from .model import digest

def rgb(path):
    with Image.open(path) as photo:
        a = photo.convert('RGB').resize((576, 320), Image.Resampling.LANCZOS)
    return (np.asarray(a, dtype=np.uint8).transpose(2, 0, 1), photo.size)

def matrix(k, size):
    values = []
    for stride in [4, 8]:
        x = np.eye(4)
        x[:3, :3] = k
        x[0] /= size[0]
        x[0] *= 576 // stride
        x[1] /= size[1]
        x[1] *= 320 // stride
        values.extend((x, np.linalg.pinv(x)))
    return np.array(values, dtype='float32')

def nuscenes(args):
    from nuscenes.nuscenes import NuScenes, NuScenesExplorer
    base = args.data / 'trainval'
    data = json.loads(args.manifest.read_text())
    sdk = NuScenes(version='v1.0-trainval', dataroot=str(base), verbose=False)
    explorer = NuScenesExplorer(sdk)
    unique = {}
    rows = []
    slots = []
    for row in data['rows']:
        if row['camera'] not in unique:
            unique[row['camera']] = len(rows)
            rows.append(row)
        slots.append(unique[row['camera']])
    if (len(rows), len(slots)) != (5719, 6019):
        raise ValueError('Expected the full nuScenes validation split.')

    def load(row):
        (xyz, z, frame) = explorer.map_pointcloud_to_image(row['lidar'], row['camera'])
        frame.close()
        (im, wh) = rgb(base / row['image'])
        (other, wh2) = rgb(base / row['previous'])
        if wh != wh2 or wh != (1600, 900):
            raise ValueError(wh)
        (x, y) = xyz[:2].astype(np.int32)
        (q, which) = np.unique((y * wh[0] + x)[::-1], return_index=True)
        gt = z[::-1][which].astype('float32')
        good = (gt > 0.1) & (gt < 80.0)
        return (im, other, matrix(data['CAM_FRONT'], wh), (q[good], gt[good]), dict(shape=[wh[1], wh[0]], weather=row['weather'], group=row['scene'], item=row['image'], previous=row['previous']))
    return (rows, slots, load)

def build(args, source=nuscenes):
    kind = args.dataset
    (ds, order, load) = source(args)
    root = args.output
    root.mkdir(exist_ok=False, parents=True)
    n = len(ds)
    new = np.lib.format.open_memmap
    images = new(root / 'rgb.npy', mode='w+', dtype='uint8', shape=(n, 3, 320, 576))
    other = new(root / 'prev.npy', mode='w+', dtype='uint8', shape=images.shape)
    calibration = new(root / 'k.npy', mode='w+', dtype='float32', shape=(n, 4, 4, 4))
    meta = []
    offset = 0
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(args.workers))
        fi = stack.enter_context((root / 'positions.i32').open('wb'))
        ft = stack.enter_context((root / 'targets.f32').open('wb'))
        for start in range(0, n, 64):
            for (i, record) in enumerate(pool.map(load, ds[start:start + 64]), start):
                (im, prev, mat, (pix, dist), row) = record
                images[i] = im
                calibration[i] = mat
                if other is not None:
                    other[i] = prev if prev is not None else 0
                np.asarray(pix, dtype=np.int32).tofile(fi)
                np.asarray(dist, dtype=np.float32).tofile(ft)
                meta.append(dict(row, start=offset, count=len(pix)))
                offset += len(pix)
            print('Cached', len(meta), '/', n, flush=True)
    images.flush()
    calibration.flush()
    if other is not None:
        other.flush()
    files = {p.name: digest(p) for p in sorted(root.glob('*')) if p.is_file()}
    (root / 'index.json').write_text(json.dumps(dict(data=kind, rows=meta, indices=order, files=files)))

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset', choices=('nu',), default='nu')
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--manifest', type=Path, required=True, help='nuScenes validation.json')
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.data.resolve() in [args.output.resolve(), *args.output.resolve().parents]:
        cli.error('The cache must be outside the dataset.')
    build(args)
if __name__ == '__main__':
    main()
