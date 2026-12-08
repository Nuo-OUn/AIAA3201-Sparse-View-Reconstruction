"""Verify the reading-only annotated mirror without importing or running it.

Run from any directory with the Python standard library. Both comparisons retain
docstrings, constants, indentation and executable tokens. Only ordinary comments,
non-significant newlines and source positions are ignored.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tokenize


ROOT = Path(__file__).resolve().parents[2]
MIRROR = ROOT / "docs/annotated_code"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def significant_tokens(data: bytes) -> list[tuple[int, str]]:
    # Keep NEWLINE, INDENT and DEDENT: unlike NL, they encode Python structure.
    ignored = {tokenize.COMMENT, tokenize.NL, tokenize.ENCODING}
    return [(item.type, item.string) for item in tokenize.tokenize(io.BytesIO(data).readline)
            if item.type not in ignored]


def syntax_tree(data: bytes) -> str:
    # type_comments=True also rejects accidental changes to typing directives.
    return ast.dump(ast.parse(data, type_comments=True), include_attributes=False)


def check_pair(source: bytes, annotated: bytes) -> dict:
    source_tokens = significant_tokens(source)
    annotated_tokens = significant_tokens(annotated)
    source_tree = syntax_tree(source)
    annotated_tree = syntax_tree(annotated)
    return {
        "source_sha256": sha256(source),
        "annotated_sha256": sha256(annotated),
        "source_bytes": len(source),
        "annotated_bytes": len(annotated),
        "source_lines": len(source.splitlines()),
        "annotated_lines": len(annotated.splitlines()),
        "ast_equal": source_tree == annotated_tree,
        "significant_tokens_equal": source_tokens == annotated_tokens,
        "significant_token_count": len(source_tokens),
        "ast_sha256": sha256(source_tree.encode("utf-8")),
        "significant_tokens_sha256": sha256(json.dumps(source_tokens).encode("utf-8")),
    }


def check_verifier() -> dict:
    # Small negative controls demonstrate that comments are ignored but changing
    # an operator, literal, indentation or docstring is detected.
    original = b'"""kept docstring"""\ndef score(x):\n    return x + 1\n'
    comment_only = b'# read me\n\n"""kept docstring"""\ndef score(x):\n    # explain it\n    return x + 1\n'
    changed_operator = original.replace(b"x + 1", b"x - 1")
    changed_constant = original.replace(b"x + 1", b"x + 2")
    changed_docstring = original.replace(b"kept docstring", b"changed docstring")
    checks = {"comment_only_accepted": all(check_pair(original, comment_only)[key]
              for key in ("ast_equal", "significant_tokens_equal"))}
    for name, value in [("operator", changed_operator), ("constant", changed_constant),
                        ("docstring", changed_docstring)]:
        result = check_pair(original, value)
        checks[f"{name}_change_rejected"] = not result["ast_equal"] and not result["significant_tokens_equal"]
    checks["indentation_change_rejected"] = significant_tokens(b"if True:\n    x = 1\n") != significant_tokens(b"if True:\n x = 1\n")
    return checks


def verify() -> dict:
    manifest_path = MIRROR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    release_path = ROOT / manifest["frozen_release"] / "acceptance_table.json"
    frozen_hashes = json.loads(release_path.read_text(encoding="utf-8"))["scientific_source_sha256"]
    rows = []
    for record in manifest["files"]:
        relative = Path(record["source"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "p4":
            raise ValueError("Annotation source must stay inside the production p4 package")
        source_path, mirror_path = ROOT / relative, MIRROR / relative
        result = check_pair(source_path.read_bytes(), mirror_path.read_bytes())
        result.update(source=relative.as_posix(), annotated=mirror_path.relative_to(ROOT).as_posix(),
                      source_unchanged_since_annotation=result["source_sha256"] == record["source_sha256"],
                      source_matches_frozen_release=result["source_sha256"] == frozen_hashes.get(relative.as_posix()),
                      inserted_comment_lines=record["inserted_comment_lines"],
                      inserted_blocks=record["inserted_blocks"])
        result["status"] = "PASS" if all(result[key] for key in (
            "ast_equal", "significant_tokens_equal", "source_unchanged_since_annotation",
            "source_matches_frozen_release")) else "FAIL"
        rows.append(result)
    expected = {row["annotated"] for row in rows}
    actual = {path.relative_to(ROOT).as_posix() for path in (MIRROR / "p4").rglob("*.py")}
    self_checks = check_verifier()
    passed = all(row["status"] == "PASS" for row in rows) and actual == expected and all(self_checks.values())
    return {
        "status": "PASS" if passed else "FAIL",
        "scope": "reading_only_mirror; production_files_preserved; no_training_or_evaluation_executed",
        "command": "python -B scripts/documentation_20261011/verify_annotated_code.py",
        "python_version": sys.version.split()[0],
        "manifest_path": manifest_path.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256(manifest_path.read_bytes()),
        "frozen_acceptance_path": release_path.relative_to(ROOT).as_posix(),
        "frozen_acceptance_sha256": sha256(release_path.read_bytes()),
        "verification_script_sha256": sha256(Path(__file__).read_bytes()),
        "files": rows,
        "file_count": len(rows),
        "inserted_comment_lines": sum(row["inserted_comment_lines"] for row in rows),
        "no_unlisted_mirror_python_files": actual == expected,
        "verifier_self_checks": self_checks,
        "limitations": [
            "AST and token equality establish comment-only source content, not equivalence of a relocated runtime.",
            "The annotated files must not be executed: imports, __file__ and source-byte fingerprints bind the production location.",
            "This check is not a new numerical benchmark or a claim of author-paper equivalence.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/project_documentation_20261011/annotation_verification.json")
    args = parser.parse_args()
    result = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "files": result["file_count"],
                      "inserted_comment_lines": result["inserted_comment_lines"],
                      "output": str(args.output)}, ensure_ascii=False))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
