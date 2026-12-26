import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parents[1]
VENDOR = Path('vendor/Synthetic2Real-Depth')
COMMIT = 'b2a776be6cca4be64c69300451d6f22081f2c403'
CHECKSUM = 'b74e2c527d9883d1e4caf2b235ec3e79f44a39027c27cc27738f64d5327c999b'
URL = f'https://codeload.github.com/DavidYan2001/Synthetic2Real-Depth/tar.gz/{COMMIT}'

def verify(folder):
    digest = hashlib.sha256()
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.suffix in {'.py', '.txt'}:
            digest.update(p.relative_to(folder).as_posix().encode() + b'\x00')
            digest.update(hashlib.sha256(p.read_bytes()).digest())
    if digest.hexdigest() != CHECKSUM:
        raise RuntimeError(f'Unexpected Syn2RealDepth files in {folder}. Expected {COMMIT}.')

def from_archive(folder):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        tmp = Path(work)
        prefix = f'Synthetic2Real-Depth-{COMMIT}/nuScenes/'
        with urlopen(URL, timeout=120) as response, tarfile.open(mode='r|gz', fileobj=response) as archive:
            for item in archive:
                if not item.isfile() or not item.name.startswith(prefix):
                    continue
                name = Path(item.name[len(prefix):])
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError(item.name)
                if name.suffix not in {'.py', '.txt'}:
                    continue
                dest = tmp / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as src, dest.open('xb') as out:
                    shutil.copyfileobj(src, out)
        verify(tmp)
        tmp.rename(folder)

def main():
    target = ROOT / VENDOR / 'nuScenes'
    if not target.exists():
        if (ROOT / '.git').exists() and shutil.which('git'):
            subprocess.run(['git', 'submodule', 'update', '--init', '--depth', '1', '--', str(VENDOR)], cwd=ROOT, check=True)
        else:
            from_archive(target)
    verify(target)
    print('Syn2RealDepth', COMMIT)
if __name__ == '__main__':
    main()
