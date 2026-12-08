"""Local-only tests of the exact remote stream protocol; never SSH or Slurm."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from p4.common import atomic_json, sha256
from scripts.sync_prepared_assets import (UploadPaused, checked_relative, remote_source, ssh_command,
                                          upload_file, verified_group, run, upload_lock)
from scripts.fetch_later_assets import download_lock


def worker_command(root, identity):
    payload = base64.urlsafe_b64encode(json.dumps(identity).encode()).decode()
    return [sys.executable, "-u", "-c", remote_source(root), payload]


def identity(data, path="weights/i3dgs/example/model.bin", receipt=False):
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "receipt": receipt}


class AssetUploadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.local, self.remote = self.root / "local", self.root / "remote"
        self.local.mkdir()
        self.remote.mkdir()

    def transmit(self, data, ident=None, remote=None):
        ident = ident or identity(data)
        source = self.local / "bytes.bin"
        source.write_bytes(data)
        return upload_file(source, ident, time.monotonic() + 15, lambda n, state: None,
                           lambda row: worker_command(remote or self.remote, row))

    def test_paths_reject_traversal_windows_separators_and_receipt_lookalikes(self):
        for path in ("../weights/x", "weights/i3dgs/../private", "weights/i3dgs/a\\b", "weights/i3dgs//a", "weights/i3dgs/./a", "weights/omega/a", "/weights/i3dgs/a"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                checked_relative(path)
        request = identity(b"bad", "weights/i3dgs/verified.json", False)
        result = subprocess.run(worker_command(self.remote, request), input=b"bad", capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Receipts must", result.stdout.decode())

    def test_interrupted_prefix_resumes_and_publishes_only_exact_bytes(self):
        data = b"0123456789" * 100000
        ident = identity(data)
        first = subprocess.Popen(worker_command(self.remote, ident), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        hello = json.loads(first.stdout.readline())
        self.assertEqual(hello, {"status": "ready", "offset": 0})
        stdout, stderr = first.communicate(input=data[:54321], timeout=10)
        self.assertEqual(first.returncode, 2, stderr)
        self.assertFalse((self.remote / ident["path"]).exists())
        partial = self.remote / (ident["path"] + ".upload.part")
        self.assertEqual(partial.read_bytes(), data[:54321])
        states = []
        source = self.local / "model.bin"
        source.write_bytes(data)
        result = upload_file(source, ident, time.monotonic() + 15, lambda n, s: states.append((n, s)), lambda row: worker_command(self.remote, row))
        self.assertIn((54321, "resuming"), states)
        self.assertEqual(result["status"], "complete")
        self.assertEqual((self.remote / ident["path"]).read_bytes(), data)
        self.assertFalse(partial.exists())
        self.assertTrue(self.transmit(data)["already_present"])

    def test_conflicting_final_and_unidentified_partial_are_preserved(self):
        data = b"verified bytes"
        ident = identity(data)
        final = self.remote / ident["path"]
        final.parent.mkdir(parents=True)
        final.write_bytes(b"other research evidence")
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            self.transmit(data)
        self.assertEqual(final.read_bytes(), b"other research evidence")
        other = "weights/i3dgs/example/another.bin"
        partial = self.remote / (other + ".upload.part")
        partial.write_bytes(b"unidentified")
        with self.assertRaisesRegex(RuntimeError, "Unidentified partial"):
            self.transmit(data, identity(data, other))
        self.assertEqual(partial.read_bytes(), b"unidentified")

    def test_corrupt_transfer_fails_remote_sha_without_final_publication(self):
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            self.transmit(b"bad", identity(b"yes"))
        self.assertFalse((self.remote / "weights/i3dgs/example/model.bin").exists())

    def make_group(self):
        data = b'{"public":true}\n'
        path = self.local / "weights/i3dgs/example/config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        lock = {"endpoint": "https://huggingface.co", "public_only": True, "assets": [{"group": "part2", "repo": "official/model", "revision": "a" * 40,
                "destination": "weights/i3dgs/example", "files": [{"filename": "config.json", "bytes": len(data), "sha256": None, "git_blob": blob}]}]}
        atomic_json(self.local / "configs/later_assets.lock.json", lock)
        atomic_json(self.remote / "configs/later_assets.lock.json", lock)
        row = {"path": "weights/i3dgs/example/config.json", "repo": "official/model", "revision": "a" * 40,
               "filename": "config.json", "bytes": len(data), "sha256": sha256(path), "official_sha256": None}
        receipt = {"status": "verified", "group": "part2", "files": [row], "asset_lock_sha256": sha256(self.local / "configs/later_assets.lock.json")}
        atomic_json(self.local / "weights/i3dgs/verified.json", receipt)
        return data, row

    def test_local_receipt_checks_official_blob_bytes_and_exact_coverage(self):
        data, row = self.make_group()
        files, path, receipt = verified_group("part2", self.local)
        self.assertEqual(files, [row])
        (self.local / row["path"]).write_bytes(b"x" * len(data))
        with self.assertRaisesRegex(ValueError, "Git blob mismatch"):
            verified_group("part2", self.local)

    def test_group_receipt_cannot_publish_before_remote_assets_verify(self):
        data, row = self.make_group()
        content = (self.local / "weights/i3dgs/verified.json").read_bytes()
        ident = identity(content, "weights/i3dgs/verified.json", True)
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            self.transmit(content, ident)
        self.assertFalse((self.remote / ident["path"]).exists())
        self.transmit(data, identity(data, row["path"]))
        self.assertEqual(self.transmit(content, ident)["status"], "complete")
        self.assertEqual((self.remote / ident["path"]).read_bytes(), content)

    def test_stalled_receiver_is_killed_at_deadline(self):
        source = self.local / "small.bin"
        source.write_bytes(b"a")
        started = time.monotonic()
        with self.assertRaises(UploadPaused):
            upload_file(source, identity(b"a"), started + .4, lambda n, s: None,
                        lambda row: [sys.executable, "-c", "import time; time.sleep(30)"])
        self.assertLess(time.monotonic() - started, 3)

    def test_local_verification_and_receipt_wait_obey_deadline(self):
        self.make_group()
        with self.assertRaises(UploadPaused):
            verified_group("part2", self.local, deadline=time.monotonic() - 1)
        started = time.monotonic()
        with self.assertRaises(UploadPaused):
            run(["part3"], max_seconds=.1, root=self.local, wait_for_receipt=True)
        self.assertLess(time.monotonic() - started, 2)
        evidence = json.loads((self.local / "logs/asset_upload_progress.json").read_text())
        self.assertEqual(evidence["status"], "paused")
        self.assertEqual(evidence["completed_files"], [])

    def test_nonfinite_and_nonpositive_deadlines_rejected(self):
        for seconds in (float("nan"), float("inf"), -float("inf"), 0, -1):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                run(["part2"], max_seconds=seconds, root=self.local)

    def test_lock_wait_is_bounded_and_never_overwrites_active_progress(self):
        log = self.local / "logs/asset_upload_progress.json"
        atomic_json(log, {"status": "active owner"})
        original = log.read_bytes()
        started = time.monotonic()
        with download_lock(self.local / "logs/asset_upload"):
            with self.assertRaises(UploadPaused):
                run(["part2"], max_seconds=.1, root=self.local, wait_for_lock=True)
            self.assertEqual(log.read_bytes(), original)
        self.assertLess(time.monotonic() - started, 2)
        with upload_lock(self.local / "logs/asset_upload", time.monotonic() + 1, wait=True):
            pass

    def test_lock_wait_does_not_swallow_unrelated_or_body_errors(self):
        with patch("scripts.sync_prepared_assets.download_lock", side_effect=RuntimeError("unrelated")):
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                with upload_lock(self.local / "logs/asset_upload", time.monotonic() + 1, wait=True):
                    self.fail("Unrelated lock error must propagate")
        with self.assertRaisesRegex(RuntimeError, "body failed"):
            with upload_lock(self.local / "logs/asset_upload", time.monotonic() + 1, wait=True):
                raise RuntimeError("body failed")

    def test_ssh_target_and_keepalive_are_fixed_and_noninteractive(self):
        command = ssh_command(identity(b"a"))
        self.assertIn("BatchMode=yes", command)
        self.assertIn("ServerAliveInterval=15", command)
        self.assertIn("ServerAliveCountMax=3", command)
        self.assertIn("hyan904@hpc2login.hpc.hkust-gz.edu.cn", command)


if __name__ == "__main__":
    unittest.main()
