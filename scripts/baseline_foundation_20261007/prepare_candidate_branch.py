"""Create a separate review repository; never initialize/change the project root."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
OUT=BASE/'candidate_branch'
FILES=('p4/part3/trainer.py','p4/part3/__main__.py')


def git(*args):
    return subprocess.check_output(['git','-c','user.name=Project4 Validation','-c','user.email=validation@example.invalid',*args],cwd=OUT,text=True,stderr=subprocess.STDOUT).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    mapping=json.loads((BASE/'fusion/integration_mapping.json').read_text())
    original={name:sha(ROOT/name) for name in FILES}
    if original[FILES[0]]!=mapping['original_product_sha256'] or original[FILES[1]]!=mapping['cli_original_sha256']:
        raise ValueError('Original product changed; review requires rebasing')
    OUT.mkdir(exist_ok=False)
    for name in FILES:
        target=OUT/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    git('init','-b','preserved-baseline')
    git('config','core.autocrlf','false')
    git('add','p4')
    git('commit','-m','Record byte-identical baseline files for isolated review')
    before=git('rev-parse','HEAD')
    git('checkout','-b','fix/independent-pseudo-rng')
    patch=ROOT/'scripts/baseline_foundation_20261007/fusion_integration.patch'
    git('apply','--check',str(patch))
    git('apply',str(patch))
    if sha(OUT/FILES[0])!=mapping['integration_result_sha256_if_applied'] or sha(OUT/FILES[1])!=mapping['cli_result_sha256_if_applied']:
        raise ValueError('Candidate does not match the reviewed source mapping')
    git('add','p4')
    git('commit','-m','Separate pseudo-view RNG with explicit recovery and migration protocol')
    after=git('rev-parse','HEAD')
    if {name:sha(ROOT/name) for name in FILES}!=original:
        raise ValueError('Original sources changed')
    receipt=dict(status='ISOLATED_REVIEW_BRANCH_ONLY',repository=str(OUT),baseline_snapshot_commit=before,candidate_commit=after,
                 branch='fix/independent-pseudo-rng',source_files=original,integration_patch_sha256=sha(patch),original_project_unchanged=True,
                 original_project_has_git=(ROOT/'.git').exists(),working_tree=git('status','--porcelain'))
    with (BASE/'candidate_branch_receipt.json').open('x') as stream:json.dump(receipt,stream,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':main()
