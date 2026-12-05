"""Install package download: link parsing, size/SHA-256 check, safe unzip, never a half package."""
import contextlib
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Src.tools import fetch_install_package as fetch

FILE_ID = '1AbCdEfGhIjKlMnOpQrStUvWxYz012345'


class FetchInstallPackageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.dest = self.tmp / 'Workspace'
        self.dest.mkdir()
        self.source = self.tmp / 'upload.zip'
        self.make_zip(self.source, {'安裝順序.txt': b'order',
                                    fetch.MARKER + '/spinnaker_python.whl': b'wheel',
                                    '02_模型權重_Db_pretrain/epoch_210.pth': b'weights' * 1000})
        self.downloads = 0

    def make_zip(self, path, files):
        with zipfile.ZipFile(path, 'w') as zf:
            for name, data in files.items():
                zf.writestr(name, data)

    def config(self, url='https://drive.google.com/file/d/{}/view?usp=sharing'.format(FILE_ID), **override):
        values = {'url': url, 'name': 'Pitcher_安裝包_test.zip', 'size': str(self.source.stat().st_size),
                  'sha256': hashlib.sha256(self.source.read_bytes()).hexdigest()}
        values.update(override)
        path = self.tmp / 'install_package.txt'
        path.write_text('# comment\n' + ''.join('{}={}\n'.format(k, v) for k, v in values.items()),
                        encoding='utf-8')
        return path

    def fake_download(self, file_id, output):
        self.assertEqual(file_id, FILE_ID)
        self.downloads += 1
        Path(output).write_bytes(self.source.read_bytes())

    def run_main(self, config):
        out = io.StringIO()
        with patch.object(fetch, 'download', side_effect=self.fake_download), contextlib.redirect_stdout(out):
            code = fetch.main(['--config', str(config), '--dest', str(self.dest)])
        return code, out.getvalue()

    def test_share_links_give_the_file_id(self):
        for url in ('https://drive.google.com/file/d/{}/view?usp=sharing'.format(FILE_ID),
                    'https://drive.google.com/open?id={}'.format(FILE_ID),
                    'https://drive.google.com/uc?export=download&id={}'.format(FILE_ID)):
            self.assertEqual(fetch.drive_file_id(url), FILE_ID)
        for url in ('', None, 'https://drive.google.com/drive/folders/'):
            self.assertIsNone(fetch.drive_file_id(url))

    def test_no_link_configured_does_nothing(self):
        code, out = self.run_main(self.config(url=''))
        self.assertEqual(code, 2)
        self.assertIn('[SKIP]', out)
        self.assertEqual(self.downloads, 0)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_downloads_checks_and_unzips_next_to_the_project(self):
        code, out = self.run_main(self.config())
        self.assertEqual(code, 0, out)
        folder = self.dest / 'Pitcher_安裝包_test'
        self.assertTrue((folder / fetch.MARKER / 'spinnaker_python.whl').is_file())
        self.assertEqual((folder / '02_模型權重_Db_pretrain/epoch_210.pth').read_bytes(), b'weights' * 1000)
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), ['Pitcher_安裝包_test'])  # zip removed
        code, out = self.run_main(self.config())
        self.assertEqual((code, self.downloads), (0, 1))  # already unzipped: no second download
        self.assertIn('already unzipped', out)

    def test_wrong_size_or_hash_leaves_no_zip_and_no_folder(self):
        for override in ({'size': '123'}, {'sha256': '0' * 64}):
            code, out = self.run_main(self.config(**override))
            self.assertEqual(code, 1)
            self.assertIn('downloaded file is wrong', out)
            self.assertEqual(list(self.dest.iterdir()), [])

    def test_incomplete_folder_is_never_overwritten(self):
        (self.dest / 'Pitcher_安裝包_test').mkdir()
        (self.dest / 'Pitcher_安裝包_test' / 'mine.txt').write_text('keep')
        code, out = self.run_main(self.config())
        self.assertEqual((code, self.downloads), (1, 0))
        self.assertEqual((self.dest / 'Pitcher_安裝包_test' / 'mine.txt').read_text(), 'keep')

    def test_unsafe_or_wrong_zip_is_rejected_without_leftovers(self):
        for files in ({'../evil.txt': b'x', fetch.MARKER + '/a.whl': b'w'},
                      {'Pitcher_安裝包_test/' + fetch.MARKER + '/a.whl': b'w'}):  # extra top folder
            self.make_zip(self.source, files)
            code, out = self.run_main(self.config())
            self.assertEqual(code, 1, out)
            self.assertEqual(list(self.dest.iterdir()), [])
            self.assertFalse((self.tmp / 'evil.txt').exists())

    def test_download_error_is_reported_not_raised(self):
        out = io.StringIO()
        with patch.object(fetch, 'download', side_effect=RuntimeError('Cannot retrieve the public link')), \
                contextlib.redirect_stdout(out):
            code = fetch.main(['--config', str(self.config()), '--dest', str(self.dest)])
        self.assertEqual(code, 1)
        self.assertIn('Cannot retrieve the public link', out.getvalue())
        self.assertIn('drive.google.com/file/d/', out.getvalue())

    def test_repository_config_names_a_package_with_size_and_hash(self):
        config = fetch.read_config(fetch.CONFIG)
        self.assertTrue(config['name'].startswith('Pitcher_') and config['name'].endswith('.zip'))
        self.assertRegex(config['sha256'], r'^[0-9a-f]{64}$')
        self.assertGreater(int(config['size']), 100 * 1000 * 1000)


if __name__ == '__main__':
    unittest.main()
