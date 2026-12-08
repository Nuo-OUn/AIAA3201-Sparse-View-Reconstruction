import argparse
import json
from pathlib import Path
from .pipeline import prepare, run, export, build_stages


def main():
    parser = argparse.ArgumentParser(description="Official i3dgs with strict train-only RGB and independent global-Sim3 evaluation")
    parser.add_argument("action", choices=["prepare", "run", "export", "evaluate", "compare", "stages"])
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--setting", choices=["full", "sparse", "smoke"])
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    args = parser.parse_args()
    if args.action == "stages":
        result = build_stages()
    else:
        if args.output is None:
            parser.error("--output is required")
        if args.action in {"prepare", "evaluate", "compare"} and args.prepared is None:
            parser.error("--prepared is required")
        if args.action == "prepare":
            if args.setting is None:
                parser.error("--setting is required")
            result = prepare(args.prepared, args.output, args.setting)
        elif args.action == "run":
            result = run(args.output)
        elif args.action == "export":
            result = export(args.output)
        else:
            from .evaluation import evaluate, compare
            result = evaluate(args.prepared, args.output, args.split) if args.action == "evaluate" else compare(args.prepared, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
