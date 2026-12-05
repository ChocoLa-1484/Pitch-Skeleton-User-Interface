"""Download and unzip the Pitcher install package (model weights + Spinnaker SDK) from Google Drive.

install.bat runs this when Db\\pretrain\\epoch_210.pth or PySpin is missing and no unzipped
Pitcher_* package folder is next to the project. The Google Drive link, file name, size and
SHA-256 come from environment\\install_package.txt; the file must be shared as
"Anyone with the link". The package is unzipped next to the project, into a folder named
after the zip, which install.bat then finds like a package unzipped by hand.

Exit codes: 0 package folder ready, 1 failed, 2 no link configured (nothing done).
"""
import argparse
import hashlib
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'environment' / 'install_package.txt'
MARKER = '01_Spinnaker_4.0.0.116'  # install.bat recognises a package folder by this subfolder


def read_config(path):
    values = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip()
    return values


def drive_file_id(url):
    """File id from a Google Drive share link (.../file/d/<id>/view or ...?id=<id>)."""
    for pattern in (r'/file/d/([\w-]{10,})', r'[?&]id=([\w-]{10,})'):
        match = re.search(pattern, url or '')
        if match:
            return match.group(1)
    return None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(file_id, output):
    """gdown follows Google's large-file confirmation page and resumes an interrupted .part file."""
    import gdown
    gdown.download(id=file_id, output=str(output), quiet=False, resume=True)


def problem_with(archive, config):
    """None when the zip matches the size and SHA-256 in the config, else what is wrong."""
    if not archive.is_file():
        return 'the download produced no file'
    size = config.get('size')
    if size and archive.stat().st_size != int(size):
        return 'size {} bytes, expected {}'.format(archive.stat().st_size, size)
    expected = config.get('sha256', '').lower()
    if expected and sha256(archive) != expected:
        return 'SHA-256 does not match'
    return None


def extract(archive, folder):
    """Unzip through a temporary sibling folder, so a failed unzip never looks like a package."""
    partial = folder.with_name(folder.name + '.partial')
    if partial.exists():
        shutil.rmtree(partial)
    base = partial.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            target = (base / member).resolve()
            if target != base and base not in target.parents:
                raise ValueError('unsafe path in zip: {}'.format(member))
        zf.extractall(partial)
    if not (partial / MARKER).is_dir():
        shutil.rmtree(partial)
        raise ValueError('the zip has no {} folder at its root'.format(MARKER))
    partial.rename(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', default=str(CONFIG), help='default: environment\\install_package.txt')
    parser.add_argument('--dest', default=str(ROOT.parent),
                        help='folder that receives the package (default: the folder that holds the project)')
    args = parser.parse_args(argv)

    config = read_config(args.config)
    file_id = drive_file_id(config.get('url'))
    if not file_id or not config.get('name'):
        print('[SKIP] No install package link in {}.'.format(args.config))
        return 2
    dest = Path(args.dest)
    archive = dest / config['name']
    folder = dest / Path(config['name']).stem
    if (folder / MARKER).is_dir():
        print('Install package already unzipped: {}'.format(folder))
        return 0
    if folder.exists():
        print('[WARNING] {} exists but is not a complete install package.'.format(folder))
        print('          Delete or rename it, then run install.bat again.')
        return 1

    size = int(config.get('size') or 0)
    print('Downloading the install package{} to {}'.format(
        ' ({:.0f} MB)'.format(size / 1e6) if size else '', dest))
    try:
        dest.mkdir(parents=True, exist_ok=True)
        download(file_id, archive)
        problem = problem_with(archive, config)
        if problem:
            if archive.exists():
                archive.unlink()
            raise ValueError('downloaded file is wrong: {}'.format(problem))
        print('Unzipping to {} ...'.format(folder))
        try:
            extract(archive, folder)
        except (ValueError, zipfile.BadZipFile):
            archive.unlink()  # the zip itself is wrong; other errors (disk full) keep it for the next run
            raise
        archive.unlink()
    except Exception as error:  # noqa: BLE001  any failure only means: no package this time
        print('[WARNING] Could not download the install package: {}'.format(error))
        print('          Open {} in a browser, download the zip and unzip it next to the project,'.format(config['url']))
        print('          keeping the Pitcher_ folder name, then run install.bat again.')
        return 1
    print('Install package ready: {}'.format(folder))
    return 0


if __name__ == '__main__':
    sys.exit(main())
