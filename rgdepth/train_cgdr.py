import argparse
from copy import deepcopy
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from .model import Student, cameras, digest, input_tensor, normalize_matrix, precision, read_weights, state_hash
from .evaluate import FixedInput
from .cgdr import Frozen, corrections, deterministic_backward, match

class Clips(Dataset):

    def __init__(self, folder, manifest, shape):
        self.sources = {name: (folder / name / 'CAM_FRONT').resolve() for name in ('samples', 'sweeps')}
        self.rows = manifest['rows']
        self.shape = shape

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        frames = []
        for field in ('image', 'previous'):
            relative = Path(row[field])
            if len(relative.parts) != 3 or relative.parts[1] != 'CAM_FRONT':
                raise ValueError('Expected a relative CAM_FRONT path')
            root = self.sources.get(relative.parts[0])
            if root is None:
                raise ValueError('Expected a samples or sweeps path')
            p = (root / relative.name).resolve()
            if p.parent != root:
                raise ValueError('Source outside the camera directory')
            (x, size) = input_tensor(p, self.shape)
            if size != (1600, 900):
                raise ValueError('Unexpected source resolution')
            frames.append(x[0])
        return (torch.stack(frames), 'night' in row['weather'], index)

def order(count):
    return torch.randperm(count, generator=torch.Generator().manual_seed(1)).tolist()

@torch.no_grad()
def sample(graphs, frames, night, k, mode):
    inputs = [[], []]
    for (clip, condition) in zip(frames, night):
        for (j, call) in enumerate(graphs):
            features = call(*clip.split(1), k, condition)
            inputs[j].append(tuple((value.clone() for value in features)))
    (views, origins, labels) = ([], [], [])
    for rows in inputs:
        (*features, q, y) = [torch.cat(group, 0) for group in zip(*rows)]
        views.append(features)
        origins.append(q)
        labels.append(y)
    (y, weight) = corrections(torch.cat(origins, 1), torch.cat(labels, 1), mode)
    return (views, y, weight)

def train(state, data, manifest, mode, workers):
    precision()
    torch.manual_seed(1)
    reference = Student(state, 'cuda', False, True, mode='band')
    clips = Clips(data / 'trainval', manifest, reference.shape)
    loader = DataLoader(clips, batch_size=12, sampler=order(len(clips)), drop_last=True, num_workers=workers)
    decoder = deepcopy(reference.decode).train().requires_grad_(True)
    deterministic_backward(decoder)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=5e-05)
    calls = [FixedInput(Frozen(reference, p), 'cuda') for p in (False, True)]
    k = cameras(normalize_matrix(manifest['CAM_FRONT'], (1600, 900), reference.shape).cuda(), *reference.shape)
    for (frames, night, ids) in loader:
        (inputs, targets, weight) = sample(calls, frames.cuda(), night.tolist(), k, mode)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for (i, features) in enumerate(inputs):
            q = reference.disp(decoder(features)['disp', 0], 0.1, 80.0)[0]
            loss = match(q, targets[:, i:i + 1], weight) / len(inputs)
            loss.backward()
            total += float(loss.detach())
        if not torch.isfinite(torch.tensor(total)):
            raise FloatingPointError('Non-finite training loss')
        optimizer.step()
        yield (dict(batch=ids.tolist(), loss=total), decoder)
        del features, inputs, q, loss, targets, weight

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('data', 'manifest', 'output', 'weights'):
        cli.add_argument('--' + field, type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--correction', choices=('coherence',), default='coherence', help='CGDR confidence rule')
    cli.add_argument('--expected-hash')
    args = cli.parse_args()
    if args.data.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        cli.error('Outputs must be outside the dataset')
    if torch.cuda.device_count() != 1:
        cli.error('Select one GPU')
    manifest = json.loads(args.manifest.read_text())
    if len(manifest['rows']) != 21463:
        cli.error('Expected train.json from rgdepth.prepare')
    state = read_weights(args.weights)
    source = state_hash(state)
    if args.expected_hash and source != args.expected_hash:
        cli.error('Starting checkpoint mismatch')
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    for (row, decoder) in train(state, args.data, manifest, args.correction, args.workers):
        history.append(row)
        if len(history) % 25 == 0:
            print('Update', len(history), row['loss'], flush=True)
    state['depth'] = {k: v.detach().cpu() for (k, v) in decoder.state_dict().items()}
    files = {}
    for (part, values) in state.items():
        path = args.output / (part + '.pth')
        torch.save(values, path)
        files[path.name] = digest(path)
    info = dict(initial=source, weights=state_hash(state), manifest=digest(args.manifest), seed=1, batch=12, optimizer='Adam', lr=5e-05, history=history, steps=len(history), correction=args.correction, target='band', files=files)
    (args.output / 'complete.json').write_text(json.dumps(info, indent=2))
    print(info['weights'])
if __name__ == '__main__':
    main()
