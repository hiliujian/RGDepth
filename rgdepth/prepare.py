import argparse
import json
from collections import Counter
from pathlib import Path
from nuScenes.manydepth.options import MonodepthOptions
from .data import ReadOnlyScenes
from .score import COUNTS

def source(data):
    settings = MonodepthOptions().parser.parse_args(['--data_path', str(data), '--running_mode', 'train'])
    return ReadOnlyScenes(settings, {}, 'trainval')

def describe(ds, idx, preserve=False):
    item = ds.nusc.sample[idx]
    frame = ds.get_cam_sample_data(idx, 'CAM_FRONT', 0)
    before = ds.nusc.get('sample_data', frame['prev'])
    after = ds.nusc.get('sample_data', frame['next'])
    if not before['timestamp'] < frame['timestamp'] < after['timestamp']:
        raise ValueError(item['token'])
    weather = ds.get_weather(idx)
    return dict(scene=ds.nusc.get('scene', item['scene_token'])['name'], token=item['token'], weather=weather if preserve or 'night' not in weather else 'night', image=frame['filename'], previous=before['filename'], following=after['filename'], lidar=item['data']['LIDAR_TOP'], camera=frame['token'])

def manifests(ds):
    if ds.camera_sensors != ['CAM_FRONT']:
        raise ValueError('Only the front-facing sequence is supported.')
    groups = {ds.nusc.get('scene', ds.nusc.sample[i]['scene_token'])['name'] for i in ds.train_idcs}
    validation = [describe(ds, ds.correct_index(i), preserve=True) for i in ds.val_idcs]
    if {r['scene'] for r in validation}.intersection(groups):
        raise RuntimeError('Training and validation scenes overlap.')
    if len(groups) != 650 or len({r['token'] for r in validation}) != 5719:
        raise ValueError(f'Unexpected nuScenes counts {len(groups)}, {len(validation)}')
    if Counter(('night' if 'night' in t['weather'] else t['weather'] for t in validation)) != COUNTS:
        raise ValueError('Weather split differs from the original protocol.')
    return validation

def check_assets(data, release):
    config = Path(__file__).resolve().parents[1] / 'configs/assets.json'
    missing = []
    for (name, group) in json.loads(config.read_text()).items():
        root = release if name == 'RELEASE' else data
        for (key, check) in (('directories', Path.is_dir), ('files', Path.is_file)):
            for item in group.get(key, []):
                if not check(root / item):
                    missing.append(f"{root / item}  {group['source']}")
    if missing:
        raise FileNotFoundError('Missing inputs from configs/assets.json:\n' + '\n'.join(missing))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--release', type=Path, help='Check training assets before preparation')
    args = parser.parse_args()
    if args.release:
        check_assets(args.data, args.release)
    if args.data.resolve() in [args.output.resolve(), *args.output.resolve().parents]:
        raise ValueError('Use a separate directory for manifests.')
    ds = source(args.data)
    val = manifests(ds)
    args.output.mkdir(parents=True, exist_ok=False)
    intrinsic = ds.get_cam_intrinsics('CAM_FRONT').tolist()
    full = [describe(ds, ds.correct_index(i), preserve=True) for i in ds.train_idcs]
    for row in full:
        del row['lidar']
    tokens = {row['token'] for row in full}
    if len(full) != 21463 or len(tokens) != len(full) or tokens.intersection((row['token'] for row in val)):
        raise ValueError('Unexpected training population or overlap with validation')
    for (name, rows) in [('validation', val), ('train', full)]:
        data = dict(CAM_FRONT=intrinsic, rows=rows)
        (args.output / (name + '.json')).write_text(json.dumps(data, indent=None if name == 'train' else 2))
        print(name, len(rows), Counter((r['weather'] for r in rows)))
if __name__ == '__main__':
    main()
