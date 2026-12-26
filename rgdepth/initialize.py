import argparse
import json
from pathlib import Path
import shutil
import torch
from .model import PARTS, digest, read_weights, state_hash
METADATA = dict(height=320, width=576, min_depth_bin=3.5, max_depth_bin=80.0)

def prepare(release, output):
    if release.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError('Keep the prepared copies separate from the source.')
    groups = ('teacher', 'daytime')
    for group in groups:
        for name in PARTS:
            path = release / f'{group}_{name}.pth'
            if not path.is_file():
                raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for group in groups:
        folder = output / group
        folder.mkdir()
        info = {}
        sources = {}
        for name in PARTS:
            source = release / f'{group}_{name}.pth'
            target = folder / f'{name}.pth'
            data = torch.load(source, map_location='cpu', weights_only=True)
            sources[name] = data
            if name == 'encoder':
                for (key, value) in METADATA.items():
                    if key in data and data[key] != value:
                        raise ValueError(f'Unexpected {key} in {source.name}')
                torch.save({**data, **METADATA}, target)
            else:
                shutil.copyfile(source, target)
            info[name] = {'source': digest(source), 'output': digest(target)}
        ident = state_hash(read_weights(folder))
        if ident != state_hash(sources):
            raise RuntimeError('Tensor mismatch in prepared files')
        results[group] = {'tensor_sha256': ident, 'files': info}
    results['same_tensors'] = results['teacher']['tensor_sha256'] == results['daytime']['tensor_sha256']
    (output / 'manifest.json').write_text(json.dumps(results, indent=2))
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.release, args.output)
    for group in ('daytime', 'teacher'):
        print(group, report[group]['tensor_sha256'])
if __name__ == '__main__':
    main()
