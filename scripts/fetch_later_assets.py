"""Fetch/check the pinned public Part 2/3 weights on CPU, without credentials."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256


class DownloadPaused(RuntimeError):
    """A bounded invocation ended; its verified identity and prefix are retained."""


@contextmanager
def download_lock(path):
    """OS-owned nonblocking lock; a crashed process cannot leave a stale lock."""
    lock = Path(str(path) + '.download.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError('Another downloader owns this exact asset') from error
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another downloader owns this exact asset') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_public_range(url, start, end, total, deadline, request_timeout=45, retries=3, opener=urlopen):
    """Read one exact range from an official public resolve URL without tokens."""
    if not 0 <= start <= end < total or retries < 1:
        raise ValueError('Invalid byte range/retry budget')
    expected = end - start + 1
    for attempt in range(retries):
        left = deadline - time.monotonic()
        if left <= 0:
            raise DownloadPaused('Download time budget reached')
        request = Request(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity',
                                       'User-Agent': 'Project4-public-asset-preparation/1.0'})
        try:
            with opener(request, timeout=min(request_timeout, left)) as response:
                final = urlparse(response.geturl())
                host = (final.hostname or '').lower()
                if final.scheme != 'https' or not (host == 'huggingface.co' or host.endswith('.huggingface.co')
                                                    or host == 'hf.co' or host.endswith('.hf.co')):
                    raise ValueError('Official asset redirected outside its HTTPS delivery domains')
                status = response.status
                content_range = response.headers.get('Content-Range')
                if status == 206:
                    if content_range != f'bytes {start}-{end}/{total}':
                        raise ValueError('Server returned an unexpected Content-Range')
                elif status == 200 and start == 0 and expected == total:
                    # Small Git-backed JSON/text files may ignore a full-file range.
                    pass
                else:
                    raise ValueError('Server did not honor the requested bounded range')
                length = response.headers.get('Content-Length')
                if length is not None and int(length) != expected:
                    raise ValueError('Range Content-Length mismatch')
                chunks, count = [], 0
                while count < expected:
                    if time.monotonic() >= deadline:
                        raise DownloadPaused('Download time budget reached while reading a range')
                    chunk = response.read(min(1024 * 1024, expected - count))
                    if not chunk:
                        raise OSError('Truncated HTTP range response')
                    chunks.append(chunk)
                    count += len(chunk)
                if response.read(1):
                    raise ValueError('HTTP range contained extra bytes')
                return b''.join(chunks)
        except DownloadPaused:
            raise
        except (HTTPError, URLError, OSError, TimeoutError) as error:
            # 401/403 are access errors, never an invitation to log in, use a
            # token, accept terms, or contact an unofficial mirror.
            if isinstance(error, HTTPError) and error.code in (401, 403, 404):
                raise RuntimeError(f'Public asset unavailable (HTTP {error.code})') from None
            if attempt + 1 == retries:
                raise RuntimeError(f'Range failed after {retries} bounded attempts: {type(error).__name__}') from None
            delay = min(2 ** attempt, max(0, deadline - time.monotonic()))
            if delay:
                time.sleep(delay)


def range_download(path, asset, spec, deadline, chunk_bytes=4 * 1024**2,
                   request_timeout=45, retries=3, workers=2, opener=urlopen):
    """Keep only a contiguous identity-bound prefix; publish after official hash.

    Concurrent range responses are appended in order. A failed/timed-out
    response never creates a hole or advances the resume offset. Existing HF
    cache intermediates are preserved independently and never assumed valid.
    """
    path = Path(path)
    if not 1 <= workers <= 4 or not 1 <= chunk_bytes <= 64 * 1024**2 or not math.isfinite(request_timeout) or request_timeout <= 0:
        raise ValueError('Invalid bounded HTTP settings')
    if not re.fullmatch(r'[0-9a-f]{40}', asset['revision']) or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', asset['repo']):
        raise ValueError('Downloads require an exact public repository and pinned commit')
    partial, metadata = Path(str(path) + '.part'), Path(str(path) + '.part.json')
    url = ('https://huggingface.co/' + quote(asset['repo'], safe='/') + '/resolve/' +
           quote(asset['revision'], safe='') + '/' + quote(spec['filename'], safe='/') + '?download=true')
    identity = {'repo': asset['repo'], 'revision': asset['revision'], 'filename': spec['filename'],
                'bytes': spec['bytes'], 'sha256': spec.get('sha256'), 'git_blob': spec.get('git_blob'), 'url': url}
    path.parent.mkdir(parents=True, exist_ok=True)
    with download_lock(path):
        if path.exists():
            validate_file(path, spec)
            return
        if partial.exists() and not metadata.exists():
            raise ValueError('Unidentified partial download retained; refusing to append')
        prior = load_json(metadata) if metadata.exists() else None
        if prior and prior.get('identity') != identity:
            raise ValueError('Partial download belongs to a different pinned asset')
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > spec['bytes']:
            raise ValueError('Partial download exceeds pinned file size')
        if shutil.disk_usage(path.parent).free < spec['bytes'] - offset + 512 * 1024**2:
            raise ValueError('Insufficient disk space for the remaining asset bytes')
        attempt_start = time.monotonic()
        def progress(status, error=None):
            record = {'identity': identity, 'status': status, 'completed_bytes': offset,
                      'updated_at': datetime.now(timezone.utc).isoformat(),
                      'process_seconds': time.monotonic() - attempt_start,
                      'retained_hf_cache_intermediates': True}
            if error:
                record['error_type'] = type(error).__name__
                record['error'] = str(error)
            atomic_json(metadata, record)
        progress('downloading')
        try:
            with partial.open('ab') as stream, ThreadPoolExecutor(max_workers=workers) as pool:
                while offset < spec['bytes']:
                    if time.monotonic() >= deadline:
                        raise DownloadPaused('Download time budget reached')
                    ranges = [(start, min(start + chunk_bytes, spec['bytes']) - 1)
                              for start in range(offset, min(offset + workers * chunk_bytes, spec['bytes']), chunk_bytes)]
                    futures = [pool.submit(read_public_range, url, start, end, spec['bytes'], deadline,
                                           request_timeout, retries, opener) for start, end in ranges]
                    for (start, end), future in zip(ranges, futures):
                        content = future.result()
                        if start != offset or len(content) != end - start + 1:
                            raise ValueError('Range ordering/length violated contiguous-prefix invariant')
                        stream.write(content)
                        stream.flush()
                        os.fsync(stream.fileno())
                        offset += len(content)
                        progress('partial')
                        print(f'Progress {asset["repo"]}/{spec["filename"]}: {offset:,}/{spec["bytes"]:,} bytes', flush=True)
            validate_file(partial, spec)
            partial.replace(path)
            progress('complete')
        except Exception as error:
            progress('paused' if isinstance(error, DownloadPaused) else 'failed', error)
            raise


def validate_file(path, spec):
    if not path.is_file() or path.stat().st_size != spec['bytes']:
        raise ValueError(f'Missing or wrong-size asset: {path}')
    digest = sha256(path)
    if spec.get('sha256'):
        if digest != spec['sha256']:
            raise ValueError(f'Official SHA-256 mismatch: {path}')
    else:
        content = path.read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        if blob != spec['git_blob']:
            raise ValueError(f'Pinned Git blob mismatch: {path}')
    return digest


def run(groups, download=False, max_seconds=1200, chunk_bytes=4 * 1024**2,
        request_timeout=45, retries=3, workers=2):
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('Download process budget must be positive')
    deadline = time.monotonic() + max_seconds
    lock_path = ROOT / 'configs/later_assets.lock.json'
    lock = load_json(lock_path)
    if lock['endpoint'] != 'https://huggingface.co' or lock['public_only'] is not True:
        raise ValueError('Only the official public Hub is supported')
    receipts = {group: [] for group in groups}
    remaining_assets = {group: sum(asset['group'] == group for asset in lock['assets']) for group in groups}
    for asset in lock['assets']:
        if asset['group'] not in groups:
            continue
        directory = (ROOT / asset['destination']).resolve()
        if not directory.is_relative_to((ROOT / 'weights').resolve()):
            raise ValueError('Asset destination escaped weights directory')
        for spec in asset['files']:
            relative = Path(spec['filename'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe asset filename')
            path = directory / relative
            if not path.is_file() and download:
                print(f'Downloading {asset["repo"]}/{spec["filename"]} ({spec["bytes"]:,} bytes)', flush=True)
                range_download(path, asset, spec, deadline, chunk_bytes, request_timeout, retries, workers)
            digest = validate_file(path, spec)
            receipts[asset['group']].append({
                'path': path.relative_to(ROOT).as_posix(), 'repo': asset['repo'],
                'revision': asset['revision'], 'filename': spec['filename'],
                'bytes': spec['bytes'], 'sha256': digest, 'official_sha256': spec.get('sha256')})
            print(f'Verified {path.relative_to(ROOT)}', flush=True)
        remaining_assets[asset['group']] -= 1
        if remaining_assets[asset['group']] == 0:
            group = asset['group']
            destination = ROOT / 'weights' / ('i3dgs' if group == 'part2' else 'geoquery')
            receipt_path = destination / 'verified.json'
            receipt = {
                'schema_version': 1, 'status': 'verified', 'group': group, 'files': receipts[group],
                'asset_lock_sha256': sha256(lock_path)}
            existing = load_json(receipt_path) if receipt_path.is_file() else None
            # File hashes above are always revalidated. Retain an identical
            # receipt byte-for-byte so read-only checks cannot invalidate an
            # immutable remote copy merely by refreshing its timestamp.
            prior_content = ({key: value for key, value in existing.items() if key != 'verified_at'}
                             if isinstance(existing, dict) else None)
            if prior_content != receipt:
                atomic_json(receipt_path, {**receipt, 'verified_at': datetime.now(timezone.utc).isoformat()})
                print(f'Group {group} complete and independently published.', flush=True)
            else:
                print(f'Group {group} reverified; existing receipt retained unchanged.', flush=True)
    for group, files in receipts.items():
        if not files:
            raise ValueError(f'No assets declared for {group}')
    print('Selected asset groups verified. No GPU job submitted.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', choices=['part2', 'part3'], default=['part2', 'part3'])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--download', action='store_true')
    mode.add_argument('--check', action='store_true')
    parser.add_argument('--max-seconds', type=float, default=1200, help='Bound this invocation; partials resume on the next run')
    parser.add_argument('--chunk-mib', type=int, default=4)
    parser.add_argument('--request-timeout', type=float, default=45)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--workers', type=int, default=2, help='Concurrent ranges for one asset, maximum four')
    args = parser.parse_args()
    try:
        run(args.groups, args.download, args.max_seconds, args.chunk_mib * 1024**2,
            args.request_timeout, args.retries, args.workers)
    except DownloadPaused as exc:
        print(f'ASSETS_PARTIAL: {exc}. Identity-bound prefixes retained; rerun the same command to resume.', flush=True)
        return 2
    except Exception as exc:
        print(f'ASSETS_NOT_READY: {type(exc).__name__}. Completed/partial files retained.', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
