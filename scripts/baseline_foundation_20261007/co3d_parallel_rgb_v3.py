"""CPU-only segmented continuation; importing/executing never starts downloads.

The outer wrapper owns the HPC fetch.lock and must exclude other executors.
Reuse the frozen sampler, materializer, archive parser and original cache schema.
Every physical GET is independently reserved, including failed GETs. Assembly
does no network I/O and never reserves the logical parent range a second time.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import urllib.request

import co3d_parallel_rgb as previous

source = previous.source
need = previous.need
file_sha = previous.file_sha
archive_index_with_guard = previous.archive_index_with_guard
download_category = previous.download_category
validate_coverage = previous.validate_coverage
SEGMENT_BYTES = 2 * 1024 * 1024
PREVIOUS_SHA256 = '1e2cd198931486016576664f73ecbe7788feb1ea0658676774a8d4ac09d6bb5a'


def validate_context(approval):
    need(file_sha(previous.__file__) == PREVIOUS_SHA256, 'Frozen parallel dependency changed')
    return previous.validate_context(approval)


class ParallelTransfer(previous.ParallelTransfer):
    """Same shared reservation/cache locks; bounded reads and reusable segments."""

    def _cached(self, path, identity):
        receipt = path.with_suffix(path.suffix + '.json')
        need(not path.is_symlink() and not receipt.is_symlink(), 'Symlinked cache is forbidden')
        if path.exists() != receipt.exists():
            raise FileExistsError('Orphaned cache; no request made; retain for explicit recovery: ' + str(path))
        if not path.exists():
            return None
        old = source.read(receipt)
        data = path.read_bytes()
        count = identity['end'] - identity['start'] + 1
        need(old['request'] == identity and old['sha256'] == source.sha(data)
             and old['bytes'] == len(data) == count, 'Cached request identity/hash changed: ' + str(path))
        if 'assembled_segments' in old:
            expected = self._segments(identity, path.name)
            rows = old['assembled_segments']
            need(len(rows) == len(expected) and count > SEGMENT_BYTES,
                 'Invalid assembled segment provenance')
            chunks = []
            for row, (segment_name, segment_identity) in zip(rows, expected):
                segment_path = source.CACHE / segment_name
                segment_receipt = segment_path.with_suffix(segment_path.suffix + '.json')
                need(row['cache_name'] == segment_name and row['request'] == segment_identity
                     and row['receipt_name'] == segment_receipt.name,
                     'Assembled segment identity changed')
                chunk = self._cached(segment_path, segment_identity)
                need(chunk is not None and row['receipt_sha256'] == file_sha(segment_receipt)
                     and row['sha256'] == source.sha(chunk) and row['bytes'] == len(chunk),
                     'Assembled segment evidence missing/changed')
                chunks.append(chunk)
            need(b''.join(chunks) == data, 'Assembled parent differs from verified segments')
        return data

    def _segments(self, identity, name):
        tag = source.sha(json.dumps({'parent_request': identity, 'parent_cache_name': name},
                                    sort_keys=True, separators=(',', ':')).encode('utf8'))
        return [(f'{tag}.segment-v2.{start}-{min(start + SEGMENT_BYTES - 1, identity["end"])}',
                 {**identity, 'start': start, 'end': min(start + SEGMENT_BYTES - 1, identity['end'])})
                for start in range(identity['start'], identity['end'] + 1, SEGMENT_BYTES)]

    def _write(self, path, identity, data, **extra):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # A crash between these exclusive writes leaves an explicit orphan. It
        # must be reviewed; no later execution silently overwrites/redownloads it.
        source.save(path.with_suffix(path.suffix + '.json'),
                    {'request': identity, 'sha256': source.sha(data), 'bytes': len(data), **extra})

    def _read_range(self, identity):
        start, end, size = (identity[key] for key in ('start', 'end', 'size'))
        count = end - start + 1
        need(count <= SEGMENT_BYTES, 'Physical GET exceeds 2 MiB bound')
        self._reserve(count, identity)
        remaining_time = self.guard(new_request=True)
        request = urllib.request.Request(identity['url'], headers={
            'Range': f'bytes={start}-{end}', 'If-Match': identity['etag'], 'Accept-Encoding': 'identity'})
        actual = 0
        chunks = []
        with self.opener(request, timeout=min(90., remaining_time - 10.)) as response:
            need(response.status == 206
                 and response.headers.get('Content-Range') == f'bytes {start}-{end}/{size}'
                 and response.headers.get('ETag') == identity['etag'],
                 'Pinned bounded Range/ETag not honored; body not read')
            need(response.headers.get('Content-Length') == str(count)
                 and response.headers.get('Content-Encoding', 'identity') == 'identity',
                 'Exact unencoded Content-Length required; body not read')
            while actual < count:
                self.guard()
                # Short reads are legal. Continue on this response, with no new
                # request or reservation, asking for only its remaining bytes.
                try:
                    chunk = response.read(count - actual)
                except http.client.IncompleteRead as error:
                    partial = error.partial
                    need(isinstance(partial, bytes) and len(partial) <= count - actual,
                         'Response exceeded reserved remainder')
                    actual += len(partial)
                    raise ValueError('Truncated response: ' + json.dumps({
                        **identity, 'expected': count, 'actual': actual,
                        'failed_reservation_retained': True})) from error
                need(isinstance(chunk, bytes) and len(chunk) <= count - actual,
                     'Invalid response or response exceeded reserved remainder')
                if not chunk:
                    raise ValueError('Truncated response: ' + json.dumps({
                        **identity, 'expected': count, 'actual': actual,
                        'failed_reservation_retained': True}))
                chunks.append(chunk)
                actual += len(chunk)
            self.guard()
        return b''.join(chunks)

    def _get(self, url, start, end, size, etag, name):
        self.guard()
        need(etag and all(type(x) is int for x in (start, end, size)) and 0 <= start <= end < size,
             'Invalid pinned request')
        need(name and PurePosixPath(name).name == name and '/' not in name and '\\' not in name,
             'Unsafe cache name')
        identity = dict(url=url, start=start, end=end, size=size, etag=etag)
        path = source.CACHE / name
        with previous._cache_lock(path):
            self.guard()
            data = self._cached(path, identity)
            if data is not None:
                return data  # Includes verified full caches from the old reader.
            if end - start + 1 <= SEGMENT_BYTES:
                data = self._read_range(identity)
                self._write(path, identity, data)
                return data
            segments = self._segments(identity, name)
            # Check every existing segment before spending anything, including
            # an orphan/corrupt later segment left by a prior interrupted call.
            for segment_name, segment_identity in segments:
                with previous._cache_lock(source.CACHE / segment_name):
                    self._cached(source.CACHE / segment_name, segment_identity)
            chunks, provenance = [], []
            for segment_name, segment_identity in segments:
                chunk = self._get(**segment_identity, name=segment_name)
                segment_receipt = (source.CACHE / segment_name).with_suffix(
                    (source.CACHE / segment_name).suffix + '.json')
                chunks.append(chunk)
                provenance.append({'cache_name': segment_name, 'receipt_name': segment_receipt.name,
                    'receipt_sha256': file_sha(segment_receipt), 'request': segment_identity,
                    'sha256': source.sha(chunk), 'bytes': len(chunk)})
            data = b''.join(chunks)
            need(len(data) == end - start + 1, 'Assembled byte coverage mismatch')
            self.guard()
            self._write(path, identity, data, assembled_segments=provenance,
                        assembly={'segment_max_bytes': SEGMENT_BYTES,
                                  'additional_reserved_bytes': 0,
                                  'executor_sha256': file_sha(__file__)})
            return data


def approved_cap(path):
    path=Path(path)
    value=source.read(path)
    need(value.get('human_user_authorized') is True and value.get('issued_at') and value.get('human_answer'), 'Explicit dated human cap amendment required')
    need(value.get('original_plan_sha256') == file_sha(source.BASE/'download_plan.json'), 'Amendment belongs to another data plan')
    need(value.get('previous_max_network_bytes') == source.CAP == 4_000_000_000, 'Original 4GB approval must remain intact')
    need(type(value.get('max_network_bytes')) is int and value['max_network_bytes']==5_000_000_000, 'Only reviewed5GBamendment accepted')
    need(value.get('failed_requests_included') is True and value.get('reuse_existing_ledger') is True, 'Append-only cumulative reservation contract required')
    return value['max_network_bytes'],file_sha(path)


def fetch_rgb_parallel(approval, *, amendment, deadline_monotonic, lock_alive, max_workers=8):
    """Explicit single continuation; never retries failures in this call."""
    need(type(max_workers) is int and 1 <= max_workers <= 16, 'Concurrency must be1..16 categories')
    cap, amendment_sha = approved_cap(amendment)
    transfer = ParallelTransfer(cap, deadline_monotonic=deadline_monotonic, lock_alive=lock_alive)
    transfer.guard()
    plan, selection, plan_sha = validate_context(approval)
    executor_sha, previous_sha = file_sha(__file__), file_sha(previous.__file__)
    selection_sha = file_sha(source.BASE / 'selection.json')
    complete = source.BASE / 'complete.json'
    if complete.exists():
        old = source.read(complete)
        need(old['status'] == 'ALL_SELECTED_INPUTS_VERIFIED' and old['plan_sha256'] == plan_sha
             and all(old[k] == selection[k] for k in selection), 'Existing completion identity changed')
        validate_coverage(old['files'], selection)
        return old
    links = source.read(source.PRIOR / 'sources/co3d_links.json')['full']
    results, failures, futures = {}, [], {}
    pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='co3d-rgb-v2')
    try:
        futures = {pool.submit(download_category, c, selection, links, transfer): c for c in plan['categories']}
        for future in as_completed(futures):
            category = futures[future]
            try:
                results[category] = future.result()
            except BaseException as error:
                transfer.stopped.set()
                failures.append({'category': category, 'error': type(error).__name__ + ': ' + str(error)})
                for pending in futures:
                    pending.cancel()
    except BaseException:
        transfer.stopped.set()
        for pending in futures:
            pending.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if failures:
        raise RuntimeError(json.dumps({'status': 'PARTIAL_OR_FAILED', 'failures': failures,
            'completed_categories_in_frozen_order': [c for c in plan['categories'] if c in results],
            'network_reserved_bytes': transfer.read_spent(), 'no_automatic_retry': True}))
    transfer.guard()
    need(set(results) == set(plan['categories']), 'Incomplete parallel category coverage')
    files = [row for category in plan['categories'] for row in results[category]]
    validate_coverage(files, selection)
    transfer.guard()
    need(file_sha(__file__) == executor_sha and file_sha(previous.__file__) == previous_sha
         and file_sha(source.BASE / 'selection.json') == selection_sha
         and file_sha(source.BASE / 'download_plan.json') == plan_sha,
         'Executor/dependency/selection/plan changed during parallel fetch')
    result = {'status': 'ALL_SELECTED_INPUTS_VERIFIED', **selection, 'files': files,
        'network_reserved_bytes': transfer.read_spent(), 'raw_root': str(source.RAW),
        'annotations': str(source.BASE / 'annotations'), 'plan_sha256': plan_sha,
        'executor_sha256': executor_sha, 'executor': 'co3d_parallel_rgb_v3.py', 'network_hard_cap_bytes': cap, 'budget_amendment_sha256': amendment_sha,
        'parallel_dependency_sha256': previous_sha, 'source_script_sha256': file_sha(source.__file__),
        'selection_sha256': selection_sha, 'parallel_category_limit': max_workers,
        'physical_range_max_bytes': SEGMENT_BYTES, 'selection_recomputed': False,
        'validation_needed_before_GPU': 'Independent HPC native annotation/RNG/frame replay and frozen input hash gate required; this downloader reports no model score.'}
    source.save(complete, result)
    return result


if __name__ == '__main__':
    print('Library only. No network started. Outer lock, unchanged approval and explicit wrapper call required.')
