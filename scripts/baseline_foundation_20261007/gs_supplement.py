"""Shared-state one-step recovery controls; preserves the original failed suite.

Official reference calls unmodified vendor train.training. Its observation hook
restores RNG and remaining camera inputs, which stock checkpoints do not save.
No render, loss, gradient, optimizer, epsilon or density math is replaced.
"""
from __future__ import annotations
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("frozen_gs",HERE/"gs_validate.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OLD=m.BASE; OUT=OLD.parent/"gs_supplement"; m.BASE=OUT


def criteria():
    return dict(step=76,source_state=75,seed=2026,loss_abs=2e-6,tensor_abs=2e-6,tensor_rtol=2e-4,
                exact_restoration=True,lr_exact=True,max_seconds=270,
                numerical_policy="Keep original FAIL. An official-repeat mismatch is reported as numerical nondeterminism, never repaired by changing epsilon or widening tolerances.",
                scope=["Repack saved actual recovery-entry state75; camera queue reconstructed from recorded sampler history, not an untouched original checkpoint file",
                       "P1 actual resume path for one complete iteration76, all training images and original initialization history",
                       "Official native train.training with RNG and remaining camera inputs restored by observation hook; no p4 module imported",
                       "Native A/B repeat and project compare share the same checkpoint and same batch",
                       "Anisotropic variant adds log([1,1.7,2.3]) to every Gaussian scale and uses a fixed nonsymmetric unit quaternion; synthetic conditioning control only",
                       "No P3 pseudo loss/branch handoff; earlier exact P3 model/Adam/RNG deserialization remains a separate result",
                       "Short math parity is independent of bitwise equality of long nondeterministic training trajectories"])


def load(path):
    import torch
    return torch.load(path,map_location="cpu",weights_only=False)


def prepare():
    import torch
    import numpy as np
    if OUT.exists():raise FileExistsError(OUT)
    m.write(OUT/"criteria.json",criteria())
    snapshot_path=OLD/"p1_resumed/observer_resume/initial_0075.pth"
    checkpoint_path=OLD/"p1_resumed/training/checkpoints/latest.pth"
    snapshot=load(snapshot_path); payload=load(checkpoint_path)
    trace=m.read(OLD/"p1_resumed/observer/trace.json")["rows"]
    order=payload["camera_order"];remaining=[]
    for row in trace:
        if not remaining:remaining=list(range(len(order)))
        chosen=order.index(row["camera"])
        remaining.remove(chosen)
    if trace[-1]["iteration"]!=75:raise ValueError("Need actual stop-at75 history")
    # Reconstruct only metadata not retained in observer tensors; record this limitation.
    payload.update(iteration=75,gaussians=snapshot["gaussians"],rng=snapshot["rng"],
                   remaining_camera_indices=remaining,trace=[],snapshots=[],reason="validation_repacked_actual_recovery_entry")
    payload["timing"]=dict(training_seconds=0.,snapshot_seconds=0.,checkpoint_seconds=0.,prior_job_seconds=0.,jobs_started=1)
    selected_rng=random.Random();selected_rng.setstate(snapshot["rng"]["python"])
    next_index=remaining[selected_rng.randint(0,len(remaining)-1)]
    for variant in ("saved", "anisotropic"):
        value=copy.deepcopy(payload)
        if variant=="anisotropic":
            capture=list(value["gaussians"])
            capture[4]=torch.nn.Parameter(capture[4].detach()+torch.log(torch.tensor([1.,1.7,2.3])))
            q=torch.tensor([.9,.2,-.15,.3]);q=q/q.norm()
            capture[5]=torch.nn.Parameter(q[None].repeat(len(capture[5]),1))
            value["gaussians"]=tuple(capture)
        torch.save(value,OUT/(variant+"_shared_checkpoint.pth"))
        for arm in ("native_a","native_b","project"):
            dest=OUT/f"{variant}_{arm}_dataset";(dest/"sparse/0").mkdir(parents=True)
            source=OLD/"p1_resumed_dataset"
            for name in ("manifest.json","sparse/0/cameras.txt","sparse/0/images.txt","sparse/0/points3D.txt"):
                shutil.copyfile(source/name,dest/name)
            (dest/"images").symlink_to(source/"images",target_is_directory=True)
    pre=dict(status="PASS",script=m.sha(__file__),frozen_validator=m.sha(HERE/"gs_validate.py"),identities=m.identities(),
             source_snapshot=str(snapshot_path),source_snapshot_sha256=m.sha(snapshot_path),source_checkpoint_sha256=m.sha(checkpoint_path),
             remaining_indices=remaining,next_camera=order[next_index],queue_reconstructed_from_recorded_camera_sequence=True,
             source_resume_gaussians_exact=m.read(OLD/"p1_comparison.json")["checks"]["restore_exact_gaussians"]["passed"],
             source_resume_rng_exact=m.read(OLD/"p1_comparison.json")["checks"]["restore_exact_rng"]["passed"],
             checkpoint_sha256={v:m.sha(OUT/(v+"_shared_checkpoint.pth")) for v in ("saved","anisotropic")})
    m.write(OUT/"preflight.json",pre);print("Supplement CPU PASS; shared state75, next camera",pre["next_camera"])


class StopAfterOne(Exception):pass


def restore_rng_native(torch,state):
    import numpy as np
    random.setstate(state["python"]);np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"]);torch.cuda.set_rng_state_all(state["cuda"])


class Observer(m.Observer):
    def __init__(self,*args,payload,native,**kwargs):
        super().__init__(*args,**kwargs);self.payload=payload;self.native=native
    def __call__(self,frame,event,arg):
        if frame.f_code is not self.function.__code__:return None
        if event=="line" and frame.f_lineno==self.begin_line and self.native:
            if self.step is not None:
                self.snapshot("post",self.step,self.model)
                raise StopAfterOne()
            cams=frame.f_locals["scene"].getTrainCameras()
            if [c.image_name for c in cams]!=self.payload["camera_order"]:
                raise ValueError("Native scene camera order differs from shared state")
            queue=self.payload["remaining_camera_indices"]
            frame.f_locals["viewpoint_stack"][:]=[cams[i] for i in queue]
            frame.f_locals["viewpoint_indices"][:]=queue
            restore_rng_native(self.torch,self.payload["rng"])
        after_backward=self.grad_pending and event=="line"
        result=super().__call__(frame,event,arg)
        if after_backward:
            self.snapshot("backward",self.step,frame.f_locals["gaussians"])
        return result


def worker(args):
    import torch
    pre=m.read(OUT/"preflight.json")
    if pre["script"]!=m.sha(__file__) or pre["identities"]!=m.identities() or m.read(OUT/"criteria.json")!=criteria():
        raise ValueError("Supplement changed after criteria freeze")
    checkpoint=OUT/(args.variant+"_shared_checkpoint.pth")
    if m.sha(checkpoint)!=pre["checkpoint_sha256"][args.variant]:raise ValueError("Shared checkpoint changed")
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Requires allocated A40")
    payload=load(checkpoint);folder=OUT/f"{args.variant}_{args.arm}";output=folder/"training"
    dataset=OUT/f"{args.variant}_{args.arm}_dataset"
    folder.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(m.VENDOR));m.seed(torch)
    native=args.arm.startswith("native")
    if native:
        spec=importlib.util.spec_from_file_location("official_supplement_train",m.VENDOR/"train.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        parser=argparse.ArgumentParser();lp=module.ModelParams(parser);op=module.OptimizationParams(parser);pp=module.PipelineParams(parser)
        options=parser.parse_args([])
        for key,value in dict(source_path=str(dataset),model_path=str(output),resolution=1,data_device="cpu",iterations=162,
                              depths="",depth_l1_weight_init=0.,depth_l1_weight_final=0.,exposure_lr_init=0.,exposure_lr_final=0.,**m.SCHEDULE).items():setattr(options,key,value)
        captured=list(payload["gaussians"])
        # Stock torch.load uses weights_only=True under this frozen PyTorch.
        # A Python float preserves the exact scalar value while avoiding a
        # NumPy scalar pickle global in this newly packed native checkpoint.
        captured[11]=float(captured[11])
        for i in range(1,7):captured[i]=torch.nn.Parameter(captured[i].detach().cuda(),requires_grad=True)
        for i in range(7,10):captured[i]=captured[i].cuda()
        torch.save((tuple(captured),75),folder/"native_checkpoint.pth")
        function=module.training;cls=module.GaussianModel
        call=lambda:function(lp.extract(options),op.extract(options),pp.extract(options),[],[],[],str(folder/"native_checkpoint.pth"),-1)
    else:
        from p4 import train as module
        original=module._reference_options
        def opts(*positional,**keywords):
            d,o=original(*positional,**keywords)
            for k,v in m.SCHEDULE.items():setattr(o,k,v)
            return d,o
        module._reference_options=opts
        (output/"checkpoints").mkdir(parents=True)
        shutil.copyfile(checkpoint,output/"checkpoints/latest.pth")
        options=module.make_parser().parse_args(["--dataset",str(dataset),"--output",str(output),"--iterations","162","--seed","2026", "--diagnostic","--checkpoint-every","75","--checkpoint-iterations","162","--resume"])
        function=module.train;cls=__import__("scene").GaussianModel;call=lambda:function(options)
    obs=Observer(function,torch,folder/"observer","native" if native else "p1",0 if native else 76,payload=payload,native=native)
    originals=obs.instrument(cls);sys.settrace(obs)
    try:call()
    except StopAfterOne:pass
    finally:
        sys.settrace(None)
        for key,value in originals.items():setattr(cls,key,value)
        obs.finish(dict(shared_checkpoint_sha256=pre["checkpoint_sha256"][args.variant],native=native,
                        reference_p4_imports=[n for n in sys.modules if n=="p4" or n.startswith("p4.")] if native else None))


def compare():
    import torch
    c=criteria();report={"original_FAIL_preserved":True,"variants":[]}
    for variant in ("saved","anisotropic"):
        cases={arm:{phase:load(OUT/f"{variant}_{arm}/observer/{phase}_{75 if phase=='initial' else 76:04}.pth") for phase in ("initial","backward","post")} for arm in ("native_a","native_b","project")}
        traces={a:m.read(OUT/f"{variant}_{a}/observer/trace.json") for a in cases};checks={}
        for left,right in (("native_b","native_a"),("project","native_a")):
            for phase in ("initial","backward","post"):
                for field in (("gaussians","rng") if phase=="initial" else ("gaussians","gradients","learning_rates") if phase=="backward" else ("gaussians","rng")):
                    exact=phase=="initial" or field in ("rng","learning_rates")
                    checks[f"{left}_vs_{right}_{phase}_{field}"]=m.tensor_compare(cases[left][phase][field],cases[right][phase][field],0 if exact else c["tensor_abs"],0 if exact else c["tensor_rtol"],torch)
            lrow,rrow=traces[left]["rows"][0],traces[right]["rows"][0]
            checks[f"{left}_vs_{right}_batch_loss"]=dict(passed=lrow["camera"]==rrow["camera"] and abs(lrow["loss"]-rrow["loss"])<=c["loss_abs"],left=lrow,right=rrow)
        restores=all(v["passed"] for k,v in checks.items() if "_initial_" in k)
        native_repeat=all(v["passed"] for k,v in checks.items() if k.startswith("native_b"))
        project=all(v["passed"] for k,v in checks.items() if k.startswith("project"))
        status="PASS" if restores and native_repeat and project else "NUMERICAL_NOT_DETERMINISTIC" if restores and not native_repeat else "FAIL"
        report["variants"].append(dict(variant=variant,status=status,restoration_exact=restores,native_repeat_pass=native_repeat,project_pass=project,checks=checks))
    m.write(OUT/"comparison.json",report)
    print([{k:v[k] for k in ('variant','status','restoration_exact','native_repeat_pass','project_pass')} for v in report['variants']])
    return report


def run():
    started=time.monotonic()
    for variant in ("saved","anisotropic"):
        for arm in ("native_a","native_b","project"):
            folder=OUT/f"{variant}_{arm}";folder.mkdir()
            command=[sys.executable,"-B",str(Path(__file__).resolve()),"--mode","worker","--variant",variant,"--arm",arm]
            with (folder/"process.log").open("x") as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,270-(time.monotonic()-started)))
    return compare()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--mode",choices=("prepare","worker","gpu","compare"),required=True)
    parser.add_argument("--variant",choices=("saved","anisotropic"));parser.add_argument("--arm",choices=("native_a","native_b","project"));args=parser.parse_args()
    if args.mode=="prepare":prepare()
    elif args.mode=="worker":worker(args)
    elif args.mode=="gpu":run()
    else:compare()


if __name__=="__main__":main()
