"""Reproduce the frozen debug submitter's missing Blocked handler in memory.

Run from the project root:
  python -B scripts/baseline_foundation_20261007/test_debug_handoff_query_failure_20261010.py

No HPC commands, claims, ledger writes, or other output files are permitted.
A successful reproduction returns zero and prints REPRODUCED_HISTORICAL_ERROR;
this is evidence of the old bug, not evidence that the submitter is repaired.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts/baseline_foundation_20261007/submit_gs_room_debug_20261010.py"


def main():
    original_path = sys.path[:]
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import submit_job as shared
        spec = importlib.util.spec_from_file_location("frozen_submitter_query_regression", TARGET)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        calls = []
        injected = shared.Blocked(
            "SCHEDULER_QUERY_FAILED", tool="sacctmgr",
            error="INJECTED_REAL_EXCEPTION_CLASS; no scheduler command executed",
        )

        def fail_query(argv):
            calls.append({"operation": "query", "argv": argv})
            if argv != ["sacctmgr", "-n", "-P", "show", "qos", "debug",
                        "format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU"]:
                raise AssertionError("Frozen query contract changed")
            raise injected

        def record_claim(path, mode):
            calls.append({"operation": "claim_intercepted", "path": str(path), "mode": mode})

        def forbidden(*args, **kwargs):
            raise AssertionError("Regression attempted a file write or subprocess")

        with patch.object(module, "deployment", return_value=None), \
             patch.object(module, "claim", side_effect=record_claim), \
             patch.object(module, "save_new", side_effect=forbidden), \
             patch.object(module.subprocess, "run", side_effect=forbidden), \
             patch.object(shared, "read_ledger", return_value={"jobs": []}), \
             patch.object(shared, "current_jobs", return_value=[]), \
             patch.object(shared, "storage_preflight", return_value={}), \
             patch.object(shared, "query", side_effect=fail_query):
            try:
                module.submit("segment", index=2, afterany="12963825")
            except shared.Blocked as exc:
                if exc is not injected:
                    raise AssertionError("Unexpected exception instance")
                caught_by_frozen_handler = isinstance(exc, (OSError, ValueError, RuntimeError, KeyError))
                if caught_by_frozen_handler:
                    raise AssertionError("Historical handler behavior changed; review this reproduction")
            else:
                raise AssertionError("Injected scheduler exception did not propagate")
        if [row["operation"] for row in calls] != ["claim_intercepted", "query"]:
            raise AssertionError("Unexpected mutation/submission sequence")
        print(json.dumps({
            "status": "REPRODUCED_HISTORICAL_ERROR",
            "target": str(TARGET),
            "target_sha256": hashlib.sha256(TARGET.read_bytes()).hexdigest(),
            "exception_class": type(injected).__name__,
            "frozen_top_level_handler_catches_exception": caught_by_frozen_handler,
            "exception_payload": injected.payload,
            "calls": calls,
            "hpc_commands_executed": 0,
            "files_written": 0,
            "scope": "Confirms the old preflight error loses structured details; does not identify the real sacctmgr failure cause.",
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        sys.path[:] = original_path


if __name__ == "__main__":
    raise SystemExit(main())
