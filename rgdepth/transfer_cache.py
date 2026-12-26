import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from .cache import build, matrix, rgb

def sparse(depth, crop=False):
    valid = (depth > 0.1) & (depth < 80.0) & np.isfinite(depth)
    if crop:
        (height, width) = depth.shape
        (top, bottom, left, right) = np.asarray([0.40810811 * height, 0.99189189 * height, 0.03594771 * width, 0.96405229 * width], dtype=int)
        region = np.zeros_like(valid)
        region[top:bottom, left:right] = True
        valid &= region
    if not valid.any():
        raise ValueError('No valid reference depth')
    return (np.flatnonzero(valid).astype(np.int32), depth[valid].astype(np.float32))

def calibration(path, field):
    for line in path.read_text().splitlines():
        if line.startswith(field + ':'):
            value = np.asarray(line.split()[1:], dtype=np.float64).reshape(3, 4)
            return value[:, :3]
    raise ValueError(f'Missing {field} in {path}')

def kitti(args):
    names = args.files.read_text().splitlines()
    with np.load(args.truth, allow_pickle=True, encoding='latin1') as archive:
        truth = archive['data']
    if len(names) != len(truth):
        raise ValueError('KITTI test list and reference depths differ in length')

    def load(index):
        (sequence, frame, side) = names[index].split()
        if side not in ('l', '2'):
            raise ValueError('Use the left-camera Eigen test split')
        folder = Path(sequence) / 'image_02/data'
        item = folder / (frame + args.extension)
        previous = folder / (f'{int(frame) - 1:010d}' + args.extension)
        if int(frame) == 0:
            previous = None
        elif not (args.data / previous).is_file():
            raise FileNotFoundError(args.data / previous)
        (image, size) = rgb(args.data / item)
        reference = rgb(args.data / previous)[0] if previous else None
        if truth[index].shape != size[::-1]:
            raise ValueError('KITTI image and reference dimensions differ')
        cam = calibration(args.data / sequence.split('/')[0] / 'calib_cam_to_cam.txt', 'P_rect_02')
        return (image, reference, matrix(cam, size), sparse(truth[index], True), dict(shape=list(size[::-1]), weather='KITTI', group=sequence, item=str(item), previous=str(previous) if previous else None))
    order = list(range(len(names)))
    return (order, order, load)

def drivingstereo(args):
    names = []
    conditions = ('rainy', 'foggy') if args.dataset == 'ds' else ('cloudy', 'sunny')
    for weather in conditions:
        images = sorted((args.data / weather / 'left-image-full-size').rglob('*.png'))
        if not images:
            raise FileNotFoundError(args.data / weather / 'left-image-full-size')
        names.extend(((weather, path) for path in images))

    def load(index):
        (weather, path) = names[index]
        relative = path.relative_to(args.data / weather / 'left-image-full-size')
        relative = Path(*('depth-map-full-size' if part == 'left-image-full-size' else part for part in relative.parts))
        label = args.data / weather / 'depth-map-full-size' / relative
        (image, size) = rgb(path)
        with Image.open(label) as picture:
            if picture.size != size:
                raise ValueError('DrivingStereo image and reference dimensions differ')
            depth = np.asarray(picture, dtype=np.float32) / 256.0
        cam = calibration(args.calibration / (path.name[:19] + '.txt'), 'P_rect_101')
        return (image, None, matrix(cam, size), sparse(depth), dict(shape=list(size[::-1]), weather=weather, group=path.name[:19], item=str(path.relative_to(args.data)), previous=None))
    order = list(range(len(names)))
    return (order, order, load)

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset', choices=('kt', 'ds', 'clear'), required=True)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--files', type=Path, help='KITTI Eigen test_files.txt')
    cli.add_argument('--truth', type=Path, help='KITTI Eigen gt_depths.npz')
    cli.add_argument('--extension', choices=('.jpg', '.png'), default='.jpg')
    cli.add_argument('--calibration', type=Path, help='DrivingStereo calibration directory')
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.data.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        cli.error('The cache must be outside the dataset.')
    if args.workers < 1:
        cli.error('--workers must be positive')
    if args.dataset == 'kt' and (not args.files or not args.truth):
        cli.error('KITTI requires --files and --truth')
    if args.dataset != 'kt' and (not args.calibration):
        cli.error('DrivingStereo requires --calibration')
    build(args, kitti if args.dataset == 'kt' else drivingstereo)
if __name__ == '__main__':
    main()
