"""CPU source preparation and asset verification; submits no jobs."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4.part2.assets import prepare_sources, verify_assets, environment_receipt

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sources", "verify", "environment-receipt"])
    action = parser.parse_args().action
    print(json.dumps({"sources": prepare_sources, "verify": verify_assets, "environment-receipt": environment_receipt}[action](), indent=2))
