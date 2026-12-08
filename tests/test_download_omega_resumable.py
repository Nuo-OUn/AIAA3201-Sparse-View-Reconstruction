"""Synthetic authorization/range tests; no token store or network is accessed."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from p4.common import atomic_json, load_json
from scripts import download_omega_resumable as omega
from scripts.fetch_later_assets import DownloadPaused


class Response(io.BytesIO):
    def __init__(self, body, first, last, size, location):
        super().__init__(body)
        self.status = 206
        self.headers = {'Content-Range': f'bytes {first}-{last}/{size}', 'Content-Length': str(len(body))}
        self.location = location

    def geturl(self):
        return self.location


class OmegaRangeTests(unittest.TestCase):
    payload = b'0123456789abcdefghijklmnopqrstuvwxyz'
    fake_token = 'hf_synthetic_fixture_not_a_credential'
    location = 'https://cas-bridge.xethub.hf.co/fixture?X-Amz-Signature=SYNTHETIC_CAPABILITY'

    def setUp(self):
        self.size = patch.object(omega, 'EXPECTED_BYTES', len(self.payload))
        self.hash = patch.object(omega, 'EXPECTED_SHA', hashlib.sha256(self.payload).hexdigest())
        self.size.start(); self.hash.start()
        self.addCleanup(self.size.stop); self.addCleanup(self.hash.stop)
        self.metadata_calls, self.range_calls = [], []

    def metadata(self, url, token, timeout):
        self.assertEqual(url, f'{omega.ENDPOINT}/{omega.REPO}/resolve/{omega.REVISION}/{omega.FILENAME}')
        self.assertEqual(token, self.fake_token)
        self.assertNotIn(token, url)
        self.assertGreater(timeout, 0)
        self.metadata_calls.append(url)
        return SimpleNamespace(commit_hash=omega.REVISION, etag=omega.EXPECTED_SHA,
                               size=len(self.payload), location=self.location)

    def opener(self, request, timeout):
        self.assertEqual(request.full_url, self.location)
        self.assertIsNone(request.get_header('Authorization'))
        self.assertNotIn(self.fake_token, repr(request.headers))
        first, last = map(int, request.get_header('Range').removeprefix('bytes=').split('-'))
        self.range_calls.append((first, last))
        return Response(self.payload[first:last + 1], first, last, len(self.payload), self.location)

    def arguments(self, root):
        return dict(destination=root / 'weights/vggt_omega', root=root, chunk_bytes=7, workers=2,
                    max_seconds=20, metadata_fetcher=self.metadata, opener=self.opener)

    def assert_no_secret_persisted(self, root, output):
        for secret in (self.fake_token, self.location, 'SYNTHETIC_CAPABILITY'):
            self.assertNotIn(secret, output)
            for path in root.rglob('*.json'):
                self.assertNotIn(secret, path.read_text())

    def test_exact_authorized_metadata_token_free_ranges_and_uploader_receipt(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            root = Path(temp)
            result = omega.download(self.fake_token, **self.arguments(root))
            path = root / 'weights/vggt_omega' / omega.FILENAME
            self.assertEqual(path.read_bytes(), self.payload)
            self.assertTrue(result['official_sha256_verified'])
            self.assertEqual(result['filename'], omega.FILENAME)
            self.assertEqual(result['revision'], omega.REVISION)
            self.assertEqual(result['sha256'], hashlib.sha256(self.payload).hexdigest())
            self.assertEqual(result['bytes'], len(self.payload))
            status = load_json(root / 'logs/local_omega_download.json')
            self.assertEqual(status['status'], 'LOCAL_WEIGHTS_VERIFIED')
            self.assertEqual(len(self.metadata_calls), 1)
            self.assertTrue(self.range_calls)
            self.assert_no_secret_persisted(root, output.getvalue())
            receipt = path.parent / 'verified.json'
            before = receipt.read_bytes()
            omega.download(self.fake_token, **self.arguments(root))
            self.assertEqual(receipt.read_bytes(), before)

    def test_partial_identity_resume_does_not_persist_signed_url(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            root = Path(temp)
            kwargs = self.arguments(root)
            kwargs['workers'] = 1
            def pausing(request, timeout):
                if request.get_header('Range') != 'bytes=0-6':
                    raise DownloadPaused(self.location + self.fake_token)
                return self.opener(request, timeout)
            with self.assertRaises(DownloadPaused):
                omega.download(self.fake_token, **{**kwargs, 'opener': pausing})
            partial = kwargs['destination'] / (omega.FILENAME + '.part')
            self.assertEqual(partial.read_bytes(), self.payload[:7])
            sidecar = load_json(Path(str(partial) + '.json'))
            self.assertEqual(sidecar['status'], 'paused')
            self.assertEqual(sidecar['completed_bytes'], 7)
            self.assertNotIn('url', sidecar['identity'])
            self.assert_no_secret_persisted(root, output.getvalue())
            omega.download(self.fake_token, **kwargs)
            self.assertEqual((kwargs['destination'] / omega.FILENAME).read_bytes(), self.payload)

    def test_wrong_pin_fails_before_any_range_and_mismatched_partial_is_retained(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            kwargs = self.arguments(root)
            def wrong(url, token, timeout):
                value = self.metadata(url, token, timeout)
                value.etag = '0' * 64
                return value
            with self.assertRaisesRegex(ValueError, 'metadata mismatch'):
                omega.download(self.fake_token, **{**kwargs, 'metadata_fetcher': wrong})
            self.assertFalse(self.range_calls)
            partial = kwargs['destination'] / (omega.FILENAME + '.part')
            partial.write_bytes(self.payload[:7])
            atomic_json(Path(str(partial) + '.json'), {'identity': {**omega.checkpoint_identity(), 'revision': '0' * 40}})
            with self.assertRaisesRegex(ValueError, 'Partial identity'):
                omega.download(self.fake_token, **kwargs)
            self.assertEqual(partial.read_bytes(), self.payload[:7])
            self.assertFalse(self.range_calls)

    def test_access_denial_is_not_retried_or_logged_with_private_details(self):
        calls = []
        def denied(url, token, timeout):
            calls.append(url)
            raise RuntimeError(self.location + self.fake_token)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            root = Path(temp)
            with self.assertRaises(RuntimeError):
                omega.download(self.fake_token, **{**self.arguments(root), 'metadata_fetcher': denied})
            self.assertEqual(len(calls), 1)
            self.assertFalse(self.range_calls)
            self.assert_no_secret_persisted(root, output.getvalue())
        with patch('sys.argv', ['download_omega_resumable.py', '--token-stdin']), \
                patch('sys.stdin', io.StringIO(self.fake_token + '\n')), \
                patch.object(omega, 'download', side_effect=RuntimeError(self.location + self.fake_token)), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(omega.main(), 1)
            self.assertNotIn(self.fake_token, output.getvalue())
            self.assertNotIn(self.location, output.getvalue())


if __name__ == '__main__':
    unittest.main()
