"""Prepare and execute isolated Part 3 stages; this entrypoint never submits jobs."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time
import uuid

from p4.common import ROOT, atomic_json
from p4.part3 import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["r0", "render", "generate", "train", "preflight"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/part3.json")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--allow-legacy-parent", action="store_true",
                        help="Explicitly adopt a legacy parent into a NEW independent-pseudo-RNG stage; never resumes an old stage")
    parser.add_argument("--origin", type=Path, help="Shared immutable R0; required by C3 round two")
    parser.add_argument("--rendered", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--branch", choices=["R0", "C0", "C1", "C2", "C3", "C5"], default="R0")
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    cfg = config(args.config)
    args.max_seconds = args.max_seconds or cfg["max_seconds"]
    if args.max_seconds <= 0:
        parser.error("max-seconds must be positive")
    if args.action == "preflight":
        from p4.part3.views import verify_assets
        _, receipt = verify_assets()
        print({"status": "assets_verified", "asset_receipt_sha256": receipt, "gpu_validation": "pending"})
        return
    if not args.output:
        parser.error("--output is required")
    started = time.perf_counter()
    attempt = {"status": "running", "action": args.action, "started_at": datetime.now(timezone.utc).isoformat(),
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "argv": __import__("sys").argv[1:]}
    attempt_path = args.output / "execution" / (uuid.uuid4().hex + ".json")
    atomic_json(attempt_path, attempt)
    try:
        if args.action in ("r0", "train"):
            if not args.dataset:
                parser.error("--dataset is required")
            if args.action == "r0":
                args.round, args.branch = 0, "R0"
            from p4.part3.trainer import train_stage
            result = train_stage(args, cfg)
        elif args.action == "render":
            if not args.dataset or not args.parent:
                parser.error("render requires --dataset and --parent")
            from p4.part3.views import render_round
            result = render_round(args, cfg)
        else:
            if not args.rendered:
                parser.error("generate requires --rendered")
            from p4.part3.views import generate_round
            result = generate_round(args, cfg)
        print(result.get("status", "unknown"), flush=True)
        attempt["status"] = result.get("status", "unknown")
    except Exception as error:
        attempt.update(status="failed", error_type=type(error).__name__, error=str(error))
        atomic_json(args.output / "failure.json", {"status": "failed", "action": args.action,
                    "error_type": type(error).__name__, "error": str(error)})
        raise
    finally:
        attempt.update(ended_at=datetime.now(timezone.utc).isoformat(), process_seconds=time.perf_counter() - started)
        atomic_json(attempt_path, attempt)


if __name__ == "__main__":
    main()
