import argparse
import json
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from nuScenes.manydepth import trainer
from .data import ReadOnlyScenes
from .model import digest
from . import garl, recompute
MODULES = ('encoder', 'depth', 'pose_encoder', 'pose')

def options(args):
    saved = sys.argv
    sys.argv = [saved[0], '--running_mode', 'train', '--data_path', str(args.data), '--log_dir', str(args.output.parent), '--model_name', args.output.name, '--num_epochs', '10', '--load_daytime_weights_folder', str(args.daytime), '--load_teacher_weights_folder', str(args.synthetic), '--load_student_weights_folder', str(args.synthetic), '--day_night_translation_path', str(args.data / 'trainval/translated/night'), '--day_clear_day_rain_translation_path', str(args.data / 'trainval/translated/rain')]
    try:
        from nuScenes.manydepth.train import opts
    finally:
        sys.argv = saved
    required = dict(pytorch_random_seed=1, batch_size=12, num_depth_bins=128, depth_binning='sid', scheduler_step_size=5, learning_rate=0.0001, min_depth_tracker=3.5, max_depth_tracker=80.0, scheduler_w=0.5, resized_height=320, resized_width=576)
    for (k, value) in required.items():
        if getattr(opts, k) != value:
            raise ValueError(f'Unexpected upstream setting {k}')
    return opts

def construct(args):
    opts = options(args)
    read_histogram = trainer.read_txt_to_tensor
    path = Path(trainer.__file__).resolve().parents[1] / 'depth_stat_day_clear_diff_origin_256bins.txt'

    def load(*a, **kw):
        kw.update(prefetch_factor=1, pin_memory=False)
        return DataLoader(*a, **kw)
    previous = (trainer.NuScenesDataset, trainer.DataLoader)
    try:
        trainer.read_txt_to_tensor = lambda _: read_histogram(str(path))
        trainer.NuScenesDataset = ReadOnlyScenes
        trainer.DataLoader = load
        run = trainer.Trainer(opts)
    finally:
        trainer.read_txt_to_tensor = read_histogram
        (trainer.NuScenesDataset, trainer.DataLoader) = previous
    del run.val_iter
    if len(run.train_loader) != 1788 or (run.min_depth_tracker, run.max_depth_tracker) != (3.5, 80.0):
        raise RuntimeError('Check data split and the depth-bin metadata of both initial checkpoints.')
    init = {}
    for (prefix, folder) in (('daytime_', args.daytime), ('teacher_', args.synthetic), ('', args.synthetic)):
        for name in MODULES:
            src = folder / (name + '.pth')
            st = torch.load(src, map_location='cpu', weights_only=True)
            tensors = {k: v for (k, v) in st.items() if torch.is_tensor(v)}
            current = run.models[prefix + name].state_dict()
            if current.keys() != tensors.keys() or any((not torch.equal(tensors[k], current[k].cpu()) for k in current)):
                raise ValueError(f'Initialization mismatch for {prefix + name}')
            init[prefix + name] = digest(src)
    (args.output / 'initialization.json').write_text(json.dumps(init, indent=2))
    recompute.install(run)
    if args.garl:
        garl.install(run)
    return run

def save_student(run):
    target = Path(run.log_path) / 'models' / f'weights_{run.epoch}'
    temporary = target.with_suffix('.writing')
    temporary.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in MODULES:
        state = run.models[name].state_dict()
        if name == 'encoder':
            state.update(height=run.opt.resized_height, width=run.opt.resized_width, min_depth_bin=run.min_depth_tracker, max_depth_bin=run.max_depth_tracker)
        path = temporary / (name + '.pth')
        torch.save(state, path)
        files[path.name] = digest(path)
    if hasattr(run, 'garl_head'):
        aux = temporary / 'auxiliary.pt'
        torch.save(run.garl_head.state_dict(), aux)
        files[aux.name] = digest(aux)
    (temporary / 'complete.json').write_text(json.dumps(dict(epoch=run.epoch, step=run.step, files=files), indent=2))
    temporary.rename(target)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'output', 'daytime', 'synthetic'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--garl', dest='garl', action='store_true', help='Enable Geometry-Aware Representation Learning')
    parser.add_argument('--epochs', type=int, choices=range(1, 11), default=10, help='Stop at this many completed epochs without changing the schedule')
    args = parser.parse_args()
    if args.data.resolve() in [args.output.resolve(), *args.output.resolve().parents]:
        parser.error('Training outputs must be outside the dataset')
    args.output.mkdir(parents=True, exist_ok=False)
    run = construct(args)
    run.save_model = lambda : save_student(run)
    run.opt.num_epochs = args.epochs
    try:
        run.train()
    finally:
        for writer in run.writers.values():
            writer.close()
if __name__ == '__main__':
    main()
