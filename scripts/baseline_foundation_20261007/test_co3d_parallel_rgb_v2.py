"""Offline v2 transport tests plus all 16 frozen parallel contract regressions."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import threading
import unittest
from unittest import mock

import co3d_parallel_rgb_v2 as subject
import test_co3d_parallel_rgb as prior_tests

# Inherit the frozen regression cases without editing their source. Their
# module global selects this new implementation only inside this test process.
prior_tests.subject = subject
source = subject.source
Response = prior_tests.Response
LIMIT = subject.SEGMENT_BYTES
URL = 'https://example.invalid/large.zip'


class ShortResponse(Response):
    def __init__(self, *args, chunk_bytes=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunk_bytes = chunk_bytes

    def read(self, n=-1):
        self.read_sizes.append(n)
        # Deliberately return a short read from the same stream, with unconsumed
        # extra bytes available to detect accidental reservation+1 reads.
        return super(Response, self).read(min(n, self.chunk_bytes))


class Offline(prior_tests.Offline):
    def identity(self, count=2 * LIMIT + 17, start=53):
        return dict(url=URL, start=start, end=start + count - 1,
                    size=start + count + 100, etag='pinned')

    def ranged_opener(self, identity, *, fail_call=None, short=True, wrong_header_call=None):
        calls, responses = [], []
        def opener(request, timeout):
            self.assertEqual(request.get_header('If-match'), identity['etag'])
            self.assertEqual(request.get_header('Accept-encoding'), 'identity')
            start, end = map(int, request.get_header('Range').removeprefix('bytes=').split('-'))
            calls.append((start, end))
            count = end - start + 1
            self.assertLessEqual(count, LIMIT)
            data = bytes([start % 251]) * count
            if fail_call == len(calls):
                data = data[:-11]
            headers = {'ETag': 'changed'} if wrong_header_call == len(calls) else {}
            factory = ShortResponse if short else Response
            extra = {'chunk_bytes': 131071} if short else {}
            response = factory(data, start=start, end=end, size=identity['size'], **headers, **extra)
            responses.append(response)
            return response
        return opener, calls, responses

    def test_short_reads_continue_same_response_without_extra_reservation(self):
        response = ShortResponse(b'abcdefghijEXTRA', end=9, size=20, chunk_bytes=3)
        opener = mock.Mock(return_value=response)
        transfer = self.transfer(10, opener=opener)
        self.assertEqual(transfer.get(URL, 0, 9, 20, 'pinned', 'short'), b'abcdefghij')
        self.assertEqual(response.read_sizes, [10, 7, 4, 1])
        self.assertEqual(opener.call_count, 1)
        self.assertEqual(transfer.read_spent(), 10)

    def test_true_eof_reports_identity_expected_actual_and_no_cache(self):
        response = ShortResponse(b'abcdefg', end=9, size=20, chunk_bytes=3)
        opener = mock.Mock(return_value=response)
        transfer = self.transfer(10, opener=opener)
        with self.assertRaisesRegex(ValueError, 'Truncated response:') as caught:
            transfer.get(URL, 0, 9, 20, 'pinned', 'eof')
        details = json.loads(str(caught.exception).split(': ', 1)[1])
        self.assertEqual((details['url'], details['start'], details['end'], details['expected'], details['actual']),
                         (URL, 0, 9, 10, 7))
        self.assertEqual(response.read_sizes, [10, 7, 4, 3])
        self.assertEqual(opener.call_count, 1)
        self.assertEqual(transfer.read_spent(), 10)
        self.assertFalse((source.CACHE / 'eof').exists())

    def test_incomplete_read_exception_counts_partial_and_is_terminal(self):
        response = Response(b'', end=9, size=20)
        response.read = mock.Mock(side_effect=http.client.IncompleteRead(b'abc', 7))
        transfer = self.transfer(10, opener=lambda *_a, **_k: response)
        with self.assertRaisesRegex(ValueError, 'Truncated response:') as caught:
            transfer.get(URL, 0, 9, 20, 'pinned', 'partial')
        details = json.loads(str(caught.exception).split(': ', 1)[1])
        self.assertEqual(details['actual'], 3)
        self.assertEqual(transfer.read_spent(), 10)
        response.read.assert_called_once_with(10)

    def test_large_range_assembly_is_compatible_and_charged_only_per_segment(self):
        identity = self.identity()
        opener, calls, responses = self.ranged_opener(identity)
        transfer = self.transfer(10 * LIMIT, opener=opener)
        data = transfer.get(**identity, name='large.payload')
        expected_ranges = [(53, 53 + LIMIT - 1), (53 + LIMIT, 53 + 2 * LIMIT - 1),
                           (53 + 2 * LIMIT, identity['end'])]
        self.assertEqual(calls, expected_ranges)
        self.assertEqual(transfer.read_spent(), len(data))
        ledger = [json.loads(line) for line in self.ledger.read_text().splitlines()]
        self.assertEqual([row['reserved_bytes'] for row in ledger], [LIMIT, LIMIT, 17])
        parent = source.read(source.CACHE / 'large.payload.json')
        self.assertEqual(parent['request'], identity)
        self.assertEqual(parent['bytes'], len(data))
        self.assertEqual(parent['assembly']['additional_reserved_bytes'], 0)
        self.assertEqual(len(parent['assembled_segments']), 3)
        for row, response in zip(parent['assembled_segments'], responses):
            self.assertEqual(subject.file_sha(source.CACHE / row['receipt_name']), row['receipt_sha256'])
            self.assertEqual(response.read_sizes[-1], row['bytes'] % 131071 or 131071)
        before = {p.name: p.stat().st_mtime_ns for p in source.CACHE.iterdir()}
        no_network = mock.Mock(side_effect=AssertionError('All segments cached'))
        self.assertEqual(self.transfer(10 * LIMIT, opener=no_network).get(**identity, name='large.payload'), data)
        self.assertEqual(subject.previous.ParallelTransfer(10 * LIMIT, deadline_monotonic=1000,
                         lock_alive=lambda: True, clock=lambda: 0, opener=no_network).get(**identity, name='large.payload'), data)
        self.assertEqual(source.Transfer(10 * LIMIT).get(**identity, name='large.payload'), data)
        no_network.assert_not_called()
        self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in source.CACHE.iterdir()})

    def test_original_full_large_cache_is_reused_without_segment_files(self):
        identity = self.identity(LIMIT + 1)
        data = b'x' * (LIMIT + 1)
        source.CACHE.mkdir()
        (source.CACHE / 'old.payload').write_bytes(data)
        source.save(source.CACHE / 'old.payload.json',
                    {'request': identity, 'sha256': source.sha(data), 'bytes': len(data)})
        self.reserve_old(len(data))
        opener = mock.Mock()
        self.assertEqual(self.transfer(3 * LIMIT, opener=opener).get(**identity, name='old.payload'), data)
        opener.assert_not_called()
        self.assertEqual(len(list(source.CACHE.iterdir())), 2)
        self.assertEqual(self.transfer(3 * LIMIT).spent, len(data))

    def test_middle_segment_eof_resume_reuses_verified_prefix_and_retains_failed_charge(self):
        identity = self.identity()
        opener, calls, _ = self.ranged_opener(identity, fail_call=2)
        transfer = self.transfer(10 * LIMIT, opener=opener)
        with self.assertRaisesRegex(ValueError, 'Truncated response:'):
            transfer.get(**identity, name='resume.payload')
        self.assertEqual(len(calls), 2)
        self.assertEqual(transfer.read_spent(), 2 * LIMIT)
        self.assertFalse((source.CACHE / 'resume.payload').exists())
        verified = {p.name: p.stat().st_mtime_ns for p in source.CACHE.iterdir()}
        self.assertEqual(len(verified), 2)
        with self.assertRaisesRegex(RuntimeError, 'PARALLEL_STOP'):
            transfer.get(**identity, name='resume.payload')
        next_opener, next_calls, _ = self.ranged_opener(identity)
        fresh = self.transfer(10 * LIMIT, opener=next_opener)
        data = fresh.get(**identity, name='resume.payload')
        self.assertEqual(next_calls, [(53 + LIMIT, 53 + 2 * LIMIT - 1), (53 + 2 * LIMIT, identity['end'])])
        self.assertEqual(fresh.read_spent(), len(data) + LIMIT)
        self.assertEqual(verified, {name: (source.CACHE / name).stat().st_mtime_ns for name in verified})

    def test_late_segment_orphan_blocks_all_new_requests(self):
        identity = self.identity()
        opener = mock.Mock()
        transfer = self.transfer(10 * LIMIT, opener=opener)
        segment_name, _ = transfer._segments(identity, 'orphan.payload')[-1]
        source.CACHE.mkdir()
        (source.CACHE / segment_name).write_bytes(b'orphan')
        with self.assertRaises(FileExistsError):
            transfer.get(**identity, name='orphan.payload')
        opener.assert_not_called()
        self.assertEqual(transfer.read_spent(), 0)

    def test_segment_header_mismatch_reads_zero_and_stops_assembly(self):
        identity = self.identity()
        opener, calls, responses = self.ranged_opener(identity, wrong_header_call=2)
        transfer = self.transfer(10 * LIMIT, opener=opener)
        with self.assertRaisesRegex(ValueError, 'Range/ETag'):
            transfer.get(**identity, name='headers.payload')
        self.assertEqual(len(calls), 2)
        self.assertEqual(responses[-1].read_sizes, [])
        self.assertEqual(transfer.read_spent(), 2 * LIMIT)
        self.assertFalse((source.CACHE / 'headers.payload').exists())

    def test_segment_cap_stops_before_next_reservation_without_parent_charge(self):
        identity = self.identity()
        opener, calls, _ = self.ranged_opener(identity)
        transfer = self.transfer(LIMIT + 5, opener=opener)
        with self.assertRaisesRegex(RuntimeError, 'DOWNLOAD_CAP_STOP'):
            transfer.get(**identity, name='capped.payload')
        self.assertEqual(len(calls), 1)
        self.assertEqual(transfer.read_spent(), LIMIT)
        self.assertFalse((source.CACHE / 'capped.payload').exists())

    def test_concurrent_segmented_ranges_share_atomic_cap_with_failed_history(self):
        self.reserve_old(7)
        identity = self.identity()
        opener, calls, _ = self.ranged_opener(identity, short=False)
        cap = 7 + 3 * LIMIT
        transfers = [self.transfer(cap, opener=opener) for _ in range(4)]
        barrier = threading.Barrier(4)
        def attempt(index):
            barrier.wait()
            try:
                transfers[index].get(**identity, name=f'concurrent{index}.payload')
            except RuntimeError:
                pass
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(attempt, range(4)))
        ledger = [json.loads(line) for line in self.ledger.read_text().splitlines()]
        self.assertLessEqual(sum(row['reserved_bytes'] for row in ledger), cap)
        self.assertEqual(sum(row['reserved_bytes'] for row in ledger), cap)
        self.assertEqual(len(calls), 3)
        self.assertEqual([row['reserved_bytes'] for row in ledger], [7, LIMIT, LIMIT, LIMIT])

    def test_changed_segment_evidence_rejects_parent_without_network(self):
        identity = self.identity(LIMIT + 1)
        opener, _, _ = self.ranged_opener(identity)
        self.transfer(5 * LIMIT, opener=opener).get(**identity, name='verify.payload')
        parent = source.read(source.CACHE / 'verify.payload.json')
        segment = source.CACHE / parent['assembled_segments'][0]['cache_name']
        segment.write_bytes(b'changed')
        no_network = mock.Mock()
        with self.assertRaisesRegex(ValueError, 'identity/hash'):
            self.transfer(5 * LIMIT, opener=no_network).get(**identity, name='verify.payload')
        no_network.assert_not_called()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Offline)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    source.save(args.receipt, {'status': 'PASS' if result.wasSuccessful() else 'FAIL',
        'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'external_requests': 0, 'gpu_seconds': 0, 'executor_sha256': subject.file_sha(subject.__file__),
        'test_sha256': subject.file_sha(__file__), 'previous_executor_sha256': subject.file_sha(subject.previous.__file__),
        'previous_test_sha256': subject.file_sha(prior_tests.__file__),
        'frozen_downloader_sha256': subject.file_sha(source.__file__)})
    raise SystemExit(not result.wasSuccessful())
