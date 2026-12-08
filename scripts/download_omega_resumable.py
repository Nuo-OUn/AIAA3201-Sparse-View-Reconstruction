"""Bounded Omega 416 download using authorized metadata and ephemeral signed ranges.

The token enters through a private stdin pipe or a hidden interactive prompt.
Only the official metadata endpoint receives it. Signed delivery URLs remain
in memory; no token, signed URL, or raw SDK exception is written to disk/logs.
This command never accepts terms, requests model access, or starts GPU work.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import getpass
import math
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlparse
from urllib.request import urlopen
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from scripts.download_omega_local import (
    ENDPOINT, REPO, FILENAME, REVISION, EXPECTED_SHA, EXPECTED_BYTES, DESTINATION,
)
from scripts.fetch_later_assets import DownloadPaused, download_lock, read_public_range


def checkpoint_identity():
    """Immutable public identifiers only; never include authenticated URLs."""
    return {'repo': REPO, 'revision': REVISION, 'filename': FILENAME,
            'sha256': EXPECTED_SHA, 'bytes': EXPECTED_BYTES}


def authenticated_location(token, timeout=45, metadata_fetcher=None):
    """Verify the exact approved checkpoint before returning a transient URL."""
    if not token or not token.startswith('hf_') or len(token) < 10:
        raise ValueError('A private stdin or hidden-prompt READ token is required')
    if metadata_fetcher is None:
        from huggingface_hub import get_hf_file_metadata
        metadata_fetcher = get_hf_file_metadata
    source = f'{ENDPOINT}/{REPO}/resolve/{REVISION}/{FILENAME}'
    try:
        metadata = metadata_fetcher(source, token=token, timeout=timeout)
    except Exception as error:
        # Keep even direct library callers from receiving request details.
        raise RuntimeError(f'Authenticated metadata request failed: {type(error).__name__}') from None
    if (metadata.commit_hash != REVISION or metadata.etag != EXPECTED_SHA
            or metadata.size != EXPECTED_BYTES):
        raise ValueError('Authenticated official checkpoint metadata mismatch')
    location = metadata.location
    parsed = urlparse(location)
    host = (parsed.hostname or '').lower()
    if (parsed.scheme != 'https' or parsed.username or parsed.password
            or not (host == 'huggingface.co' or host.endswith('.huggingface.co')
                    or host == 'hf.co' or host.endswith('.hf.co'))):
        raise ValueError('Official checkpoint has an unexpected delivery destination')
    return location


def verify_checkpoint(path):
    if path.stat().st_size != EXPECTED_BYTES or sha256(path) != EXPECTED_SHA:
        raise ValueError('Omega checkpoint size/SHA-256 mismatch; retained for diagnosis')


def publish_verified(path, root=ROOT):
    """Publish the same receipt fields consumed by the existing Omega uploader."""
    path, root = Path(path), Path(root)
    verify_checkpoint(path)
    content = {**checkpoint_identity(), 'source': f'{ENDPOINT}/{REPO}/resolve/{REVISION}/{FILENAME}',
               'official_sha256_verified': True}
    receipt_path = path.parent / 'verified.json'
    previous = load_json(receipt_path) if receipt_path.exists() else None
    comparable = ({key: value for key, value in previous.items() if key != 'verified_at_utc'}
                  if isinstance(previous, dict) else None)
    if comparable == content:
        receipt = previous
    else:
        receipt = {**content, 'verified_at_utc': datetime.now(timezone.utc).isoformat()}
        atomic_json(receipt_path, receipt)
    local_status = {'status': 'LOCAL_WEIGHTS_VERIFIED', 'path': str(path), **receipt}
    local_path = root / 'logs/local_omega_download.json'
    if not local_path.exists() or load_json(local_path) != local_status:
        atomic_json(local_path, local_status)
    return receipt


def download(token, destination=DESTINATION, root=ROOT, max_seconds=21600,
             chunk_bytes=4 * 1024**2, workers=4, request_timeout=45, retries=3,
             metadata_fetcher=None, opener=urlopen):
    """Download a contiguous prefix under an OS lock, then verify the whole file.

    Existing SDK intermediates remain untouched. New .part metadata binds
    only to exact public checkpoint identifiers. Ranges never carry a token.
    The signed location is refreshed periodically or once on CDN expiry.
    """
    if (not math.isfinite(max_seconds) or max_seconds <= 0 or not 1 <= workers <= 4
            or not 1 <= chunk_bytes <= 64 * 1024**2 or not math.isfinite(request_timeout)
            or request_timeout <= 0 or not 1 <= retries <= 5):
        raise ValueError('Invalid bounded download settings')
    destination, root = Path(destination), Path(root)
    path = destination / FILENAME
    partial, sidecar = Path(str(path) + '.part'), Path(str(path) + '.part.json')
    identity = checkpoint_identity()
    started = time.monotonic()
    deadline = started + max_seconds
    location = None
    offset = 0
    destination.mkdir(parents=True, exist_ok=True)

    def fresh_location():
        left = deadline - time.monotonic()
        if left <= 0:
            raise DownloadPaused('Bounded download time budget reached')
        return authenticated_location(token, min(request_timeout, left), metadata_fetcher)

    def progress(status, error=None):
        record = {'identity': identity, 'status': status, 'completed_bytes': offset,
                  'updated_at_utc': datetime.now(timezone.utc).isoformat(),
                  'process_seconds': time.monotonic() - started,
                  'credentials_persisted': False, 'signed_urls_persisted': False}
        # Raw request/SDK messages may contain signed URLs. Record only type.
        if error is not None:
            record['error_type'] = type(error).__name__
        atomic_json(sidecar, record)

    try:
        with download_lock(path):
            # Always validate current authorized metadata, even for a retained
            # local file. This does not accept terms or request access.
            location = fresh_location()
            refreshed = time.monotonic()
            if path.exists():
                result = publish_verified(path, root)
                print('Existing Omega 416 checkpoint verified; receipt preserved.', flush=True)
                return result
            if partial.exists() and not sidecar.exists():
                raise ValueError('Unknown partial identity; refusing to append')
            previous = load_json(sidecar) if sidecar.exists() else None
            if previous and previous.get('identity') != identity:
                raise ValueError('Partial identity differs from the pinned Omega 416 checkpoint')
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > EXPECTED_BYTES:
                raise ValueError('Partial file exceeds pinned checkpoint size')
            if shutil.disk_usage(destination).free < EXPECTED_BYTES - offset + 256 * 1024**2:
                raise ValueError('Insufficient disk space for remaining checkpoint bytes')
            progress('downloading')
            print(f'Approved Omega 416 checkpoint: resuming at {offset:,}/{EXPECTED_BYTES:,} bytes.', flush=True)
            try:
                expiry_refreshes = 0
                with partial.open('ab') as stream, ThreadPoolExecutor(max_workers=workers) as pool:
                    while offset < EXPECTED_BYTES:
                        if time.monotonic() >= deadline:
                            raise DownloadPaused('Bounded download time budget reached')
                        if time.monotonic() - refreshed >= 300:
                            location = fresh_location()
                            refreshed = time.monotonic()
                        ranges = [(start, min(start + chunk_bytes, EXPECTED_BYTES) - 1)
                                  for start in range(offset, min(offset + workers * chunk_bytes, EXPECTED_BYTES), chunk_bytes)]
                        futures = [pool.submit(read_public_range, location, start, end, EXPECTED_BYTES, deadline,
                                               request_timeout, retries, opener) for start, end in ranges]
                        try:
                            for (start, end), future in zip(ranges, futures):
                                content = future.result()
                                if start != offset or len(content) != end - start + 1:
                                    raise ValueError('Noncontiguous or incomplete range result')
                                stream.write(content)
                                stream.flush()
                                os.fsync(stream.fileno())
                                offset += len(content)
                                progress('partial')
                                print(f'Omega 416 progress: {offset:,}/{EXPECTED_BYTES:,} bytes.', flush=True)
                            expiry_refreshes = 0
                        except RuntimeError as error:
                            # This exact sanitized message comes from the
                            # shared range helper; never print the exception.
                            if str(error) == 'Public asset unavailable (HTTP 403)' and expiry_refreshes < 1:
                                location = fresh_location()
                                refreshed = time.monotonic()
                                expiry_refreshes += 1
                                continue
                            raise
                verify_checkpoint(partial)
                partial.replace(path)
                result = publish_verified(path, root)
                progress('complete')
                print('SUCCESS: official Omega 416 checkpoint fully verified; no GPU job submitted.', flush=True)
                return result
            except BaseException as error:
                progress('paused' if isinstance(error, (DownloadPaused, KeyboardInterrupt)) else 'failed', error)
                raise
    finally:
        token = ''
        location = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--token-stdin', action='store_true', help='Read a token from a private stdin pipe, never arguments')
    parser.add_argument('--max-seconds', type=float, default=21600)
    parser.add_argument('--chunk-mib', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--request-timeout', type=float, default=45)
    parser.add_argument('--retries', type=int, default=3)
    args = parser.parse_args()
    token = ''
    try:
        if args.token_stdin:
            token = sys.stdin.readline(4096).strip()
        elif sys.stdin.isatty():
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                token = getpass.getpass('Approved Hugging Face READ token (hidden): ').strip()
        else:
            raise ValueError('Use --token-stdin with a private pipe or an interactive hidden prompt')
        download(token, max_seconds=args.max_seconds, chunk_bytes=args.chunk_mib * 1024**2,
                 workers=args.workers, request_timeout=args.request_timeout, retries=args.retries)
        return 0
    except DownloadPaused:
        print('OMEGA_PARTIAL: bounded invocation paused; identity-bound prefix retained.', flush=True)
        return 2
    except KeyboardInterrupt:
        print('OMEGA_INTERRUPTED: partial data retained.', flush=True)
        return 130
    except Exception as error:
        print(f'OMEGA_NOT_READY: {type(error).__name__}; no credential or server-response details printed.', flush=True)
        return 1
    finally:
        token = ''


if __name__ == '__main__':
    raise SystemExit(main())
