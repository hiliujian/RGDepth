import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

def invoke(module, *arguments, capture=False):
    result = subprocess.run([sys.executable, '-m', module, *map(str, arguments)], check=True, text=True, capture_output=capture)
    return result.stdout.strip() if capture else None

def main():
    parser = argparse.ArgumentParser(description='Train RGDepth')
    parser.add_argument('stage', nargs='?', default='all', choices=['prepare', 'local', 'garl', 'cgdr', 'all'])
    args = parser.parse_args()
    if not os.environ.get('NUS') or not os.environ.get('RUN'):
        parser.error('Set NUS and RUN to absolute dataset and output paths')
    (data, run) = (Path(os.environ['NUS']).resolve(), Path(os.environ['RUN']).resolve())
    if run == data or data in run.parents:
        parser.error('RUN must be outside the dataset directory')
    defaults = {'CUDA_VISIBLE_DEVICES': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1'}
    for (name, value) in defaults.items():
        os.environ.setdefault(name, value)
    invoke('rgdepth.setup')

    def prepare():
        if not os.environ.get('RELEASE'):
            parser.error('Set RELEASE to the official nuScenes stage checkpoint directory')
        invoke('rgdepth.prepare', '--data', data, '--output', run / 'manifests', '--release', os.environ['RELEASE'])
        invoke('rgdepth.initialize', '--release', os.environ['RELEASE'], '--output', run / 'init')
        invoke('rgdepth.cache', '--data', data, '--manifest', run / 'manifests/validation.json', '--output', run / 'cache')

    def adapt(name):
        flags = ['--garl'] if name == 'garl' else []
        invoke('rgdepth.adapt', '--data', data, '--output', run / name, '--daytime', run / 'init/daytime', '--synthetic', run / 'init/teacher', *flags)
        for epoch in range(10):
            invoke('rgdepth.evaluate', '--cache', run / 'cache', '--mode', 'ordinary', '--weights', run / name / 'models' / f'weights_{epoch}', '--tag', f'{name}_E{epoch}', '--output', run / 'eval' / f'{name}_E{epoch}')

    def refine():
        reference = ['--reference', run / 'eval/local_E4/accuracy.csv', '--tag', 'local_E4', '--mode', 'ordinary']
        files = [run / 'eval' / f'garl_E{epoch}' / 'accuracy.csv' for epoch in range(10)]
        best = invoke('rgdepth.score', *reference, '--best-tag', *files, capture=True)
        if not re.fullmatch('garl_E[0-9]', best):
            raise ValueError('Invalid GARL checkpoint selection')
        invoke('rgdepth.train_cgdr', '--weights', run / 'garl/models' / f"weights_{best.split('_E')[1]}", '--data', data, '--manifest', run / 'manifests/train.json', '--correction', 'coherence', '--output', run / 'student')
        for mode in ['ordinary', 'proper']:
            invoke('rgdepth.evaluate', '--weights', run / 'student', '--cache', run / 'cache', '--tag', 'RGDepth', '--mode', mode, '--output', run / 'eval' / f'rgdepth_{mode}')
        scores = invoke('rgdepth.score', *reference, *sorted((run / 'eval').glob('*/accuracy.csv')), capture=True)
        (run / 'scores.json').write_text(scores + '\n')
        print(scores)
    if args.stage in ['prepare', 'all']:
        prepare()
    if args.stage in ['local', 'all']:
        adapt('local')
    if args.stage in ['garl', 'all']:
        adapt('garl')
    if args.stage in ['cgdr', 'all']:
        refine()
if __name__ == '__main__':
    main()
