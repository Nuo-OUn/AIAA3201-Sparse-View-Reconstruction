"""Reproduce the actual report collision, then exercise the fixed command runner."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
import geoquery_native_install as native


def main():
    out=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native/verification_repair_v1/command_collision_regression'
    out.mkdir(parents=True,exist_ok=False)
    native.OUT=out
    child=out/'room_native_parser.json'
    native.save(child,{'child_status':'PASS'})
    try:
        native.save(child,{'returncode':0})
    except FileExistsError:
        old_failure=True
    else:
        raise AssertionError('Original failure not reproduced')
    # The real subprocess writes its own report; launcher must keep it intact.
    command=[sys.executable,'-B','-c',
        'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); assert json.loads(p.read_text())["child_status"]=="PASS"; print("retained child report")',str(child)]
    row=native.run('room_native_parser',command,cwd=ROOT,timeout=15)
    assert row['returncode']==0
    assert native.read(child)=={'child_status':'PASS'}
    assert native.read(out/'room_native_parser.command.json')==row
    result={'status':'PASS','count':4,'tests':['old same-name metadata save fails','fixed subprocess returns zero',
        'child report preserved','separate command metadata matches real return code'],
        'reproduced_previous_failure':old_failure,'gpu_seconds':0}
    native.save(out/'receipt.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
