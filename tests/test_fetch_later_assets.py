"""Bounded official HTTP range downloading and crash-safe resume contracts."""
import hashlib
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import URLError

from scripts.fetch_later_assets import DownloadPaused, range_download, read_public_range, run, validate_file
from p4.common import atomic_json, load_json


class Response(io.BytesIO):
    def __init__(self, value, start, end, total, status=206):
        super().__init__(value)
        self.status = status
        self.headers = {'Content-Length': str(len(value)), 'Content-Range': f'bytes {start}-{end}/{total}'}

    def geturl(self):
        return 'https://cdn-lfs.hf.co/public-fixture'


class RangeTests(unittest.TestCase):
    payload = b'0123456789abcdefghijklmnopqrstuvwxyz'

    def spec(self):
        return {'filename': 'model.bin', 'bytes': len(self.payload),
                'sha256': hashlib.sha256(self.payload).hexdigest(), 'git_blob': None}

    def opener(self, request, timeout):
        self.assertIsNone(request.get_header('Authorization'))
        self.assertGreater(timeout, 0)
        self.assertTrue(request.full_url.startswith('https://huggingface.co/'))
        begin, end = map(int, request.get_header('Range').removeprefix('bytes=').split('-'))
        return Response(self.payload[begin:end + 1], begin, end, len(self.payload))

    def test_concurrent_ranges_publish_only_hash_verified_exact_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.bin'
            asset = {'repo': 'official/model', 'revision': 'a' * 40}
            range_download(path, asset, self.spec(), time.monotonic() + 10,
                           chunk_bytes=7, workers=2, opener=self.opener)
            self.assertEqual(path.read_bytes(), self.payload)
            self.assertFalse(Path(str(path) + '.part').exists())
            self.assertEqual(load_json(Path(str(path) + '.part.json'))['status'], 'complete')

    def test_paused_download_resumes_contiguous_prefix_and_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.bin'
            asset = {'repo': 'official/model', 'revision': 'a' * 40}
            def pausing(request, timeout):
                if request.get_header('Range') != 'bytes=0-6':
                    raise DownloadPaused('fixture process boundary')
                return self.opener(request, timeout)
            with self.assertRaises(DownloadPaused):
                range_download(path, asset, self.spec(), time.monotonic() + 10,
                               chunk_bytes=7, workers=1, opener=pausing)
            self.assertFalse(path.exists())
            self.assertEqual(Path(str(path) + '.part').read_bytes(), self.payload[:7])
            self.assertEqual(load_json(Path(str(path) + '.part.json'))['completed_bytes'], 7)
            with self.assertRaisesRegex(ValueError, 'different pinned'):
                range_download(path, {**asset, 'revision': 'b' * 40}, self.spec(), time.monotonic() + 10, opener=self.opener)
            range_download(path, asset, self.spec(), time.monotonic() + 10,
                           chunk_bytes=7, workers=2, opener=self.opener)
            self.assertEqual(path.read_bytes(), self.payload)

    def test_wrong_content_range_is_rejected_before_appending(self):
        def wrong(request, timeout):
            response = self.opener(request, timeout)
            response.headers['Content-Range'] = 'bytes 1-7/36'
            return response
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.bin'
            with self.assertRaisesRegex(ValueError, 'Content-Range'):
                range_download(path, {'repo': 'official/model', 'revision': 'a' * 40}, self.spec(),
                               time.monotonic() + 10, chunk_bytes=7, workers=1, opener=wrong)
            self.assertEqual(Path(str(path) + '.part').stat().st_size, 0)
            self.assertFalse(path.exists())

    def test_retry_is_bounded_and_whole_file_200_only_allowed_for_exact_request(self):
        attempts = []
        def flaky(request, timeout):
            attempts.append(request)
            if len(attempts) == 1:
                raise URLError('fixture transient failure')
            return self.opener(request, timeout)
        with patch('scripts.fetch_later_assets.time.sleep'):
            actual = read_public_range('https://huggingface.co/public/resolve/hash/file', 0, 6, len(self.payload),
                                       time.monotonic() + 10, retries=2, opener=flaky)
        self.assertEqual(actual, self.payload[:7])
        self.assertEqual(len(attempts), 2)
        def ignored(request, timeout):
            return Response(self.payload, 0, len(self.payload) - 1, len(self.payload), 200)
        with self.assertRaisesRegex(ValueError, 'honor'):
            read_public_range('https://huggingface.co/public/resolve/hash/file', 0, 6, len(self.payload),
                              time.monotonic() + 10, opener=ignored)
        actual = read_public_range('https://huggingface.co/public/resolve/hash/file', 0, len(self.payload) - 1,
                                   len(self.payload), time.monotonic() + 10, opener=ignored)
        self.assertEqual(actual, self.payload)

    def test_hash_mismatch_keeps_evidence_and_never_publishes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.bin'
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                range_download(path, {'repo': 'official/model', 'revision': 'a' * 40},
                               {**self.spec(), 'sha256': '0' * 64}, time.monotonic() + 10,
                               chunk_bytes=7, workers=2, opener=self.opener)
            self.assertFalse(path.exists())
            self.assertEqual(Path(str(path) + '.part').read_bytes(), self.payload)
            self.assertEqual(load_json(Path(str(path) + '.part.json'))['status'], 'failed')

    def test_complete_group_publishes_before_later_group_is_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            available = root / 'weights/i3dgs/model.bin'
            available.parent.mkdir(parents=True)
            available.write_bytes(self.payload)
            lock = {'endpoint': 'https://huggingface.co', 'public_only': True, 'assets': [
                {'group': 'part2', 'repo': 'official/part2', 'revision': 'a' * 40,
                 'destination': 'weights/i3dgs', 'files': [self.spec()]},
                {'group': 'part3', 'repo': 'official/part3', 'revision': 'b' * 40,
                 'destination': 'weights/geoquery', 'files': [self.spec()]}]}
            atomic_json(root / 'configs/later_assets.lock.json', lock)
            with patch('scripts.fetch_later_assets.ROOT', root), self.assertRaises(ValueError):
                run(['part2', 'part3'], download=False)
            receipt = load_json(root / 'weights/i3dgs/verified.json')
            self.assertEqual(receipt['status'], 'verified')
            self.assertEqual(receipt['group'], 'part2')
            self.assertFalse((root / 'weights/geoquery/verified.json').exists())

    def test_recheck_keeps_receipt_bytes_but_still_verifies_all_file_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'weights/i3dgs/model.bin'
            model.parent.mkdir(parents=True)
            model.write_bytes(self.payload)
            lock = {'endpoint': 'https://huggingface.co', 'public_only': True, 'assets': [
                {'group': 'part2', 'repo': 'official/part2', 'revision': 'a' * 40,
                 'destination': 'weights/i3dgs', 'files': [self.spec()]}]}
            atomic_json(root / 'configs/later_assets.lock.json', lock)
            with patch('scripts.fetch_later_assets.ROOT', root):
                run(['part2'], download=False)
                receipt = root / 'weights/i3dgs/verified.json'
                original, modified = receipt.read_bytes(), receipt.stat().st_mtime_ns
                with patch('scripts.fetch_later_assets.validate_file', wraps=validate_file) as checked:
                    run(['part2'], download=False)
                    self.assertEqual(checked.call_count, 1)
                self.assertEqual(receipt.read_bytes(), original)
                self.assertEqual(receipt.stat().st_mtime_ns, modified)
                model.write_bytes(b'x' * len(self.payload))
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    run(['part2'], download=False)
                self.assertEqual(receipt.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
