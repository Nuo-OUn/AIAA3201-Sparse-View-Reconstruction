"""The bounded archive finisher must not turn partial bytes into readiness."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import finish_extra_data as finisher
from p4.common import atomic_json, load_json


class FinishExtraDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "p4").mkdir()
        (self.root / "p4/extra_data.py").write_text("# fixed source")
        atomic_json(self.root / "configs/extra_data.json", {"archive": {"path": "data/archive.zip", "bytes": 20, "md5": "0" * 32}})
        (self.root / "data").mkdir()
        (self.root / "data/archive.zip.part").write_bytes(b"x" * 20)

    def test_wait_timeout_leaves_active_downloader_and_prefix_untouched(self):
        with patch.object(finisher, "_pid_alive", return_value=True), patch.object(finisher.time, "monotonic", side_effect=[0., 2.]), patch.object(finisher, "verify_process") as verify, patch("builtins.print"):
            with self.assertRaises(TimeoutError):
                finisher.finish(6712, 1, root=self.root)
        verify.assert_not_called()
        self.assertEqual((self.root / "data/archive.zip.part").read_bytes(), b"x" * 20)
        self.assertEqual(load_json(self.root / "logs/extra_data_finish.json")["status"], "paused")

    def test_nonfinite_limits_and_noninteger_pids_are_rejected_before_wait(self):
        for pid, seconds, poll in ((True, 10, 1), (3.5, 10, 1), (0, 10, 1),
                                   (6712, float("nan"), 1), (6712, float("inf"), 1),
                                   (6712, 10, float("nan")), (6712, 10, float("inf"))):
            with self.subTest(pid=pid, seconds=seconds, poll=poll), patch.object(finisher, "_pid_alive") as alive:
                with self.assertRaises(ValueError):
                    finisher.finish(pid, seconds, root=self.root, poll_seconds=poll)
                alive.assert_not_called()

    def test_wrong_size_never_starts_verification(self):
        (self.root / "data/archive.zip.part").write_bytes(b"short")
        with patch.object(finisher, "_pid_alive", return_value=False), patch.object(finisher, "verify_process") as verify, patch("builtins.print"):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                finisher.finish(6712, 10, root=self.root)
        verify.assert_not_called()
        self.assertEqual(load_json(self.root / "logs/extra_data_finish.json")["status"], "needs_attention")

    def test_failed_verifier_never_claims_readiness(self):
        with patch.object(finisher, "_pid_alive", return_value=False), patch.object(finisher, "verify_process", side_effect=RuntimeError("official MD5 mismatch")), patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "MD5 mismatch"):
                finisher.finish(6712, 10, root=self.root)
        status = load_json(self.root / "logs/extra_data_finish.json")
        self.assertEqual(status["status"], "needs_attention")
        self.assertTrue(status["no_upload_performed"])
        self.assertFalse((self.root / "data/archive.zip").exists())

    def test_zero_exit_without_receipt_cannot_claim_readiness(self):
        with patch.object(finisher, "_pid_alive", return_value=False), patch.object(finisher, "verify_process"), patch("builtins.print"):
            with self.assertRaises(FileNotFoundError):
                finisher.finish(6712, 10, root=self.root)
        self.assertEqual(load_json(self.root / "logs/extra_data_finish.json")["status"], "needs_attention")

    def test_verification_timeout_recovers_only_terminated_child_marker(self):
        (self.root / "logs").mkdir()
        archive = self.root / "data/archive.zip"
        marker = archive.with_name(archive.name + ".download.lock")
        for owner in (8123, 9999):
            atomic_json(marker, {"pid": owner, "archive": str(archive.resolve())})
            process = Mock(pid=8123)
            process.wait.side_effect = [finisher.subprocess.TimeoutExpired("verify", 1), 0]
            with self.subTest(owner=owner), patch.object(finisher.subprocess, "Popen", return_value=process), patch.object(finisher, "_pid_alive", return_value=False), patch.object(finisher.time, "monotonic", return_value=0.):
                with self.assertRaises(TimeoutError):
                    finisher.verify_process(self.root, archive, 1., Mock())
            process.kill.assert_called_once()
            self.assertEqual(marker.exists(), owner != 8123)


if __name__ == "__main__":
    unittest.main()
