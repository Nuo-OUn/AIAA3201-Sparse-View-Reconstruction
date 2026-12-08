"""CPU check that the non-mutating observer captures real loop boundaries."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
script=Path(__file__).with_name("gs_validate.py")
spec=importlib.util.spec_from_file_location("gs_validation",script)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Number:
    def item(self): return .25
    def backward(self): self.done=True


def native_shaped_loop():
    gaussians=SimpleNamespace(update_learning_rate=lambda step:None,get_xyz=[1,2],
                             optimizer=SimpleNamespace(param_groups=[dict(name="xyz",lr=.001)]))
    viewpoint_cam=SimpleNamespace(image_name="train.png")
    for iteration in range(1,4):
        gaussians.update_learning_rate(iteration)
        Ll1=Number()
        loss=Number()
        loss.backward()
        assert loss.done


class Observer(m.Observer):
    def snapshot(self,phase,step,model):
        self.saved.add((phase,step))


observer=Observer(native_shaped_loop,None,m.BASE/"gs_cpu_observer","native")
sys.settrace(observer)
try:
    native_shaped_loop()
finally:
    sys.settrace(None)
assert [row["iteration"] for row in observer.rows]==[1,2,3]
assert [row["camera"] for row in observer.rows]==["train.png"]*3
assert observer.saved=={("initial",0),("backward",1),("post",1),("post",3)}
print("Observer CPU boundary checks PASS; official/project loss and math untouched")
