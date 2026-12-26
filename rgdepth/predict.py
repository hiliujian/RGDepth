import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .model import Student, input_tensor, cameras, normalize_matrix, read_weights, state_hash, precision, MODES, EXTRA_ORIGINS

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--previous', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--camera', type=Path, help="3x3 calibration matrix at the image's original size")
    p.add_argument('--light', choices=('day', 'night'), required=True)
    p.add_argument('--mode', choices=MODES, default='proper')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--expected-hash', help='Require this identifier for all four student modules')
    args = p.parse_args()
    precision()
    shape = (320, 576)
    (rgb, size) = input_tensor(args.image, shape)
    prev = None
    if args.previous:
        if args.previous.samefile(args.image):
            p.error('The pair requires distinct camera frames.')
        (prev, size0) = input_tensor(args.previous, shape)
        if size0 != size:
            p.error('Both frames must come from the same camera at the same resolution.')
        prev = prev.to(args.device)
    if not args.camera and size != (1600, 900):
        p.error('Supply --camera for images outside nuScenes.')
    config = args.camera or Path(__file__).resolve().parents[1] / 'configs/front.json'
    matrix = json.loads(config.read_text())
    k = cameras(normalize_matrix(matrix, size, shape).to(args.device), *shape)
    state = read_weights(args.weights)
    identity = state_hash(state)
    if args.expected_hash and args.expected_hash != identity:
        p.error('Unexpected checkpoint identity.')
    with torch.no_grad():
        model = Student(state, args.device, prev is not None, args.mode in EXTRA_ORIGINS, mode=args.mode)
        depth = model(rgb.to(args.device), prev, k, args.light == 'night')[0, 0].cpu().numpy()
    if not np.isfinite(depth).all() or depth.min() <= 0 or depth.shape != shape:
        raise ValueError('Invalid depth output')
    if args.output.suffix != '.npy':
        p.error('Output must use the .npy extension.')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('xb') as f:
        np.save(f, depth)
    print(json.dumps(dict(model=identity, mode=args.mode, shape=shape, output=str(args.output))))
if __name__ == '__main__':
    main()
