"""Small CPU fixtures exercise the exact remote Omega stream and completion gate."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from p4.common import atomic_json
from scripts.sync_omega_weight import (DIRECTORY, PIN, UploadPaused, remote_source, run,
                                        ssh_command, transfer, verify_local)


class OmegaUploadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.local, self.remote = self.root / "local", self.root / "remote"
        self.local.mkdir()
        self.remote.mkdir()
        self.data = b"official Omega fixture\n" * 15000
        self.pin = dict(PIN, bytes=len(self.data), sha256=hashlib.sha256(self.data).hexdigest())
        self.source = self.local / DIRECTORY / PIN["filename"]
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(self.data)
        self.final = self.remote / DIRECTORY / PIN["filename"]
        self.receipt = self.remote / DIRECTORY / "verified.json"
        self.access = self.remote / "logs/omega_access.json"

    def command(self):
        return [sys.executable, "-u", "-c", remote_source(self.remote, self.pin)]

    def transmit(self):
        return transfer(self.source, time.monotonic() + 10, lambda n, state: None,
                        pin=self.pin, command=self.command())

    def test_official_pins_and_noninteractive_primary_target_are_fixed(self):
        self.assertEqual(PIN["revision"], "1041e80fc0e911235d3426b0a3d9a81075111a53")
        self.assertEqual(PIN["sha256"], "e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896")
        self.assertEqual(PIN["bytes"], 4576703488)
        command = ssh_command()
        self.assertIn("BatchMode=yes", command)
        self.assertIn("ServerAliveInterval=15", command)
        self.assertIn("ServerAliveCountMax=3", command)
        self.assertIn("hyan904@hpc2login.hpc.hkust-gz.edu.cn", command)

    def test_interrupted_prefix_has_no_receipt_then_resumes_and_sets_gate(self):
        process = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(json.loads(process.stdout.readline()), {"status": "ready", "offset": 0})
        _, stderr = process.communicate(input=self.data[:517], timeout=10)
        self.assertEqual(process.returncode, 2, stderr)
        self.assertFalse(self.final.exists())
        self.assertFalse(self.receipt.exists())
        self.assertFalse(self.access.exists())
        self.assertEqual(Path(str(self.final) + ".upload.part").read_bytes(), self.data[:517])
        states = []
        result = transfer(self.source, time.monotonic() + 10, lambda n, state: states.append((n, state)),
                          pin=self.pin, command=self.command())
        self.assertIn((517, "resuming"), states)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.final.read_bytes(), self.data)
        receipt = json.loads(self.receipt.read_text())
        self.assertEqual(receipt, dict(self.pin, official_sha256=self.pin["sha256"], official_bytes=self.pin["bytes"]))
        self.assertEqual(json.loads(self.access.read_text())["status"], "WEIGHTS_READY")
        self.assertTrue(self.transmit()["already_present"])

    def test_corrupt_bytes_never_publish_checkpoint_receipt_or_access_gate(self):
        self.source.write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            self.transmit()
        self.assertFalse(self.final.exists())
        self.assertFalse(self.receipt.exists())
        self.assertFalse(self.access.exists())

    def test_existing_conflicting_final_is_retained_without_readiness(self):
        self.final.parent.mkdir(parents=True)
        self.final.write_bytes(b"existing research evidence")
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            self.transmit()
        self.assertEqual(self.final.read_bytes(), b"existing research evidence")
        self.assertFalse(self.receipt.exists())
        self.assertFalse(self.access.exists())

    def test_foreign_partial_identity_and_stale_receipt_are_rejected(self):
        self.final.parent.mkdir(parents=True)
        partial = Path(str(self.final) + ".upload.part")
        partial.write_bytes(b"prefix")
        with self.assertRaisesRegex(RuntimeError, "Unidentified"):
            self.transmit()
        atomic_json(Path(str(self.final) + ".upload.part.json"), dict(self.pin, revision="wrong"))
        with self.assertRaisesRegex(RuntimeError, "different pinned"):
            self.transmit()
        atomic_json(self.receipt, self.pin)
        with self.assertRaisesRegex(RuntimeError, "Receipt exists without"):
            self.transmit()
        self.assertEqual(partial.read_bytes(), b"prefix")
        self.assertFalse(self.access.exists())

    def test_local_receipt_must_be_complete_and_file_hash_must_match(self):
        receipt = self.local / DIRECTORY / "verified.json"
        atomic_json(receipt, self.pin)
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify_local(self.local, pin=self.pin)
        atomic_json(receipt, dict(self.pin, official_sha256_verified=True))
        self.assertEqual(verify_local(self.local, pin=self.pin)[0], self.source)
        self.source.write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_local(self.local, pin=self.pin)

    def test_missing_receipt_wait_is_bounded_and_never_starts_ssh(self):
        started = time.monotonic()
        with patch("scripts.sync_omega_weight.transfer") as mocked:
            with self.assertRaises(UploadPaused):
                run(max_seconds=.1, wait_for_receipt=True, root=self.local)
            mocked.assert_not_called()
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(json.loads((self.local / "logs/omega_upload_progress.json").read_text())["status"], "paused")

    def test_stalled_receiver_is_killed_by_shared_deadline(self):
        started = time.monotonic()
        with self.assertRaises(UploadPaused):
            transfer(self.source, started + .3, lambda n, state: None, pin=self.pin,
                     command=[sys.executable, "-c", "import time; time.sleep(30)"])
        self.assertLess(time.monotonic() - started, 2)

    def test_invalid_deadlines_are_rejected(self):
        for seconds in (0, -1, float("nan"), float("inf")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                run(seconds, root=self.local)


if __name__ == "__main__":
    unittest.main()
