"""Offline transport/ZIP regressions; no external network, GPU or dataset download."""
import hashlib
import io
import json
from pathlib import Path
import struct
import types
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

import co3d_full_assets as subject


class Response(io.BytesIO):
    def __init__(self, payload=b'abcd', status=206, **headers):
        super().__init__(payload)
        self.status = status
        self.headers = {'Content-Range': 'bytes 0-3/10', 'Content-Length': '4', 'ETag': 'pinned', **headers}
        self.requests = []

    def read(self, count=-1):
        self.requests.append(count)
        return super().read(count)


class Transfers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='co3d_offline_')
        self.base = Path(self.tmp.name)
        self.patches = [mock.patch.object(subject, 'BASE', self.base/'receipts'),
                        mock.patch.object(subject, 'CACHE', self.base/'cache')]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.tmp.cleanup()

    def get(self, transfer):
        return transfer.get('https://example.invalid/archive.zip', 0, 3, 10, 'pinned', 'part')

    def test_exact_cap_and_verified_resume(self):
        response = Response()
        with mock.patch.object(subject, 'open_bounded', return_value=response) as opener:
            transfer = subject.Transfer(4)
            self.assertEqual(self.get(transfer), b'abcd')
            self.assertEqual(self.get(subject.Transfer(4)), b'abcd')
            self.assertEqual(opener.call_count, 1)
        self.assertEqual(response.requests, [4])
        self.assertEqual(subject.Transfer(4).spent, 4)

    def test_cap_stops_before_request(self):
        with mock.patch.object(subject, 'open_bounded') as opener:
            with self.assertRaisesRegex(RuntimeError, 'DOWNLOAD_CAP_STOP'):
                self.get(subject.Transfer(3))
            opener.assert_not_called()
        self.assertFalse((subject.BASE/'network_reservations.jsonl').exists())

    def test_header_mismatches_read_nothing(self):
        cases = [Response(status=200), Response(**{'Content-Range': 'bytes 1-4/10'}),
                 Response(**{'ETag': 'changed'}), Response(**{'Content-Length': '5'}),
                 Response(**{'Content-Encoding': 'gzip'})]
        for response in cases:
            with self.subTest(headers=response.headers, status=response.status):
                with mock.patch.object(subject, 'open_bounded', return_value=response):
                    with self.assertRaises(ValueError):
                        self.get(subject.Transfer(100))
                self.assertEqual(response.requests, [])
        self.assertEqual(subject.Transfer(100).spent, 20)

    def test_truncated_failed_read_still_charged(self):
        response = Response(b'abc')
        with mock.patch.object(subject, 'open_bounded', return_value=response):
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                self.get(subject.Transfer(4))
        self.assertEqual(subject.Transfer(4).spent, 4)
        self.assertFalse((subject.CACHE/'part').exists())

    def test_never_reads_above_reservation(self):
        response = Response(b'abcde')
        with mock.patch.object(subject, 'open_bounded', return_value=response):
            self.assertEqual(self.get(subject.Transfer(4)), b'abcd')
        self.assertEqual(response.requests, [4])

    def test_orphan_file_or_receipt_never_requests(self):
        subject.CACHE.mkdir(parents=True)
        for filename in ('part', 'part.json'):
            path = subject.CACHE/filename
            path.write_text('orphan')
            with mock.patch.object(subject, 'open_bounded') as opener:
                with self.assertRaises(FileExistsError):
                    self.get(subject.Transfer(4))
                opener.assert_not_called()
            path.unlink()
        self.assertFalse((subject.BASE/'network_reservations.jsonl').exists())

    def test_cache_hash_mutation_rejected(self):
        with mock.patch.object(subject, 'open_bounded', return_value=Response()):
            self.get(subject.Transfer(4))
        (subject.CACHE/'part').write_bytes(b'abce')
        with mock.patch.object(subject, 'open_bounded') as opener:
            with self.assertRaisesRegex(ValueError, 'identity/hash'):
                self.get(subject.Transfer(4))
            opener.assert_not_called()

    def test_cache_identity_mutation_rejected(self):
        with mock.patch.object(subject, 'open_bounded', return_value=Response()):
            self.get(subject.Transfer(4))
        with mock.patch.object(subject, 'open_bounded') as opener:
            with self.assertRaises(ValueError):
                subject.Transfer(4).get('https://example.invalid/other.zip', 0, 3, 10, 'pinned', 'part')
            opener.assert_not_called()

    def test_redirect_does_not_drain_body(self):
        handler = subject.NoRedirect()
        response = Response(b'large redirect body')
        request = urllib.request.Request('https://example.invalid/archive.zip')
        with self.assertRaises(urllib.error.HTTPError):
            handler.http_error_302(request, response, 302, 'Found', {'location': 'https://example.invalid/redirect'})
        self.assertEqual(response.requests, [])


class ZipDirectories(unittest.TestCase):
    def test_standard_and_zip64_preserve_original_member_offsets(self):
        for count in (2, 65535, 65536):
            with self.subTest(count=count):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as writer:
                    for i in range(count):
                        writer.writestr(f'{i:05d}.jpg', b'image')
                blob = buf.getvalue()
                with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                    expected = archive.infolist()
                    start = archive.start_dir
                end = blob.rfind(b'PK\x05\x06')
                if count > 65535:
                    zip64 = struct.unpack_from('<4sLQL', blob, end-20)[2]
                    length = struct.unpack_from('<4sQ2H2L4Q', blob, zip64)[-2]
                else:
                    length = struct.unpack_from('<4s4H2LH', blob, end)[5]
                actual = subject.directory_entries(blob[start:start+length], count)
                self.assertEqual([(x.filename,x.header_offset,x.CRC,x.compress_size,x.file_size) for x in actual],
                                 [(x.filename,x.header_offset,x.CRC,x.compress_size,x.file_size) for x in expected])
                with tempfile.TemporaryDirectory(prefix='co3d_index_') as temp:
                    with mock.patch.object(subject, 'BASE', Path(temp)):
                        url = 'https://example.invalid/archive.zip'
                        subject.save(subject.BASE/'archive_heads/archive.zip.json',
                                     {'size': len(blob), 'etag': 'pinned', 'url': url})
                        transfer = mock.Mock()
                        transfer.get.side_effect = lambda _url, start, end, *_args: blob[start:end+1]
                        _, indexed = subject.archive_index(transfer, url)
                        self.assertEqual([(x.filename,x.header_offset,x.CRC) for x in indexed],
                                         [(x.filename,x.header_offset,x.CRC) for x in expected])

    def test_directory_wrong_count_rejected(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as archive:
            archive.writestr('frame.jpg', b'image')
        data = buf.getvalue()
        end = data.rfind(b'PK\x05\x06')
        entry = struct.unpack_from('<4s4H2LH', data, end)
        with self.assertRaises(ValueError):
            subject.directory_entries(data[entry[6]:entry[6]+entry[5]], 2)

    def test_fetch_lock_contention_prevents_body_execution(self):
        with tempfile.TemporaryDirectory(prefix='co3d_lock_') as temp:
            fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=mock.Mock(side_effect=BlockingIOError))
            with mock.patch.object(subject, 'BASE', Path(temp)), mock.patch.object(subject.os, 'name', 'posix'), \
                    mock.patch.dict('sys.modules', {'fcntl': fcntl}), mock.patch.object(subject, '_fetch_locked') as body:
                with self.assertRaises(BlockingIOError):
                    subject.fetch('unused')
                body.assert_not_called()
                self.assertEqual(fcntl.flock.call_args.args[1], 6)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    output = subject.BASE/'offline_transport_regression.json'
    subject.save(output, {'status': 'PASS' if result.wasSuccessful() else 'FAIL',
        'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'external_requests': 0, 'gpu_seconds': 0,
        'source_sha256': subject.sha(Path(subject.__file__).read_bytes()),
        'test_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Transport bounds, failed request reservation, immutable cache identity, orphan guard, redirect guard, ZIP/ZIP64 metadata. Full native frame selection still requires independent replay after data approval.'})
    raise SystemExit(not result.wasSuccessful())
