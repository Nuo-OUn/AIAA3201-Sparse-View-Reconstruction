"""Independent Graphdeco training-entry parity and real process-resume diagnostics.

The reference executes the pinned vendor train.training function. Observers never
replace render/loss/optimizer math. Diagnostic options and Scene shuffle=False
(P3 only) are explicit configuration changes. No benchmark is retrained.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "runs/baseline_foundation_20261007/gs_foundation"
VENDOR = ROOT / "vendor/gaussian-splatting"
SOURCE = ROOT / "runs/part2/DL3DV-2/sparse/dataset"
COMMIT = "54c035f7834b564019656c3e3fcc3646292f727d"
SCHEDULE = dict(densify_from_iter=10, densification_interval=20,
                densify_until_iter=121, opacity_reset_interval=60)
TRACKED = ["p4/train.py", "p4/geometry.py", "p4/part3/trainer.py", "p4/part3/__init__.py"]
PARAMS = ["_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"]


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("Output must stay in the dedicated gs_foundation namespace")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def criteria():
    return dict(schema_version=1, seed=2026, official_iterations=162, p3_r0_iterations=160,
                stop_after=75, schedule=SCHEDULE, loss_abs=2e-6,
                tensor_abs=2e-6, tensor_rtol=2e-4, lr_abs=1e-14,
                short_tensor_abs=2e-5, short_tensor_rtol=2e-3,
                exact_required=["camera sequence", "tensor shapes", "active SH degree", "density/reset event sequence", "RNG state and remaining queue after resume"],
                threshold_basis="Single-step float32 reduction/CUDA atomics: absolute2e-6 plus relative2e-4; short trajectory absolute2e-5 plus relative2e-3. Branch/count/RNG mismatches never excused by numeric tolerances.",
                scope=["One real centered DL3DV sparse training graph and original initialization, seed2026",
                       "Accelerated diagnostic density schedule, not default 30k convergence or benchmark score",
                       "P3 R0 real-only shared foundation; no pseudo loss, GeoQuery, weighted confidence or branch handoff",
                       "Official native entry accepts public optimization options; project options altered only to the same diagnostic density schedule",
                       "P3 official reference Scene(shuffle=False), public native Scene option, matches P3 sorted cameras; reference imports no p4 module",
                       "Natural actual added/removed counts are required to claim density/pruning coverage; otherwise coverage is UNVERIFIED",
                       "Native official optional fused_ssim/separate_sh branches remain active if installed; observed flags recorded",
                       "P1 and native omit optimizer at iteration162; P3 R0 ends160 with update, compared to native iteration160",
                       "No held-out RGB or reference poses; all old inputs/checkpoints remain read-only"],
                snapshots=[1, 75, 160, 162], max_job_seconds=840, no_downloads=True)


def identities():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(VENDOR), *args], text=True, env=env).strip()
    head = git("rev-parse", "HEAD")
    if head != COMMIT or git("diff", "--name-only", "--ignore-submodules=untracked", "HEAD"):
        raise ValueError("Pinned native reference has tracked modifications")
    submodules = git("submodule", "status", "--recursive")
    if any(line.startswith(("+", "U")) for line in submodules.splitlines()):
        raise ValueError("Native submodule commit changed")
    return dict(script=sha(__file__), project={p:sha(ROOT/p) for p in TRACKED}, vendor_commit=head,
                vendor_train=sha(VENDOR/"train.py"), vendor_model=sha(VENDOR/"scene/gaussian_model.py"),
                submodules=submodules)


def prepare():
    if BASE.exists():
        raise FileExistsError("Preserve previous gs foundation evidence")
    write(BASE/"criteria.json", criteria())  # Freeze before inspecting numeric results.
    identity = identities()
    manifest = read(SOURCE/"manifest.json")
    if manifest["split"] != "train" or manifest.get("reference_poses_used"):
        raise ValueError("Expected original train-only sparse bridge")
    cameras = []
    for line in (SOURCE/"sparse/0/cameras.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            data = line.split(); w,h = map(int,data[2:4]); pars=list(map(float,data[4:]))
            if data[1] != "PINHOLE" or pars[2:] != [w/2,h/2]:
                raise ValueError("Direct native parity requires exactly centered PINHOLE K")
            cameras.append(dict(id=data[0], width=w, height=h, params=pars))
    source_hashes = {p:sha(SOURCE/p) for p in ["manifest.json", "sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt"]}
    for row in manifest["frames"]:
        if sha(SOURCE/"images"/row["name"]) != row["sha256"] or row["name"] in manifest.get("test_names", []):
            raise ValueError("Training RGB provenance failed")
    # Exact copies keep native/project PLY-cache generation away from frozen inputs.
    import shutil
    for suite in ("p1", "p3"):
        for arm in ("native", "continuous", "resumed"):
            dest=BASE/f"{suite}_{arm}_dataset"
            (dest/"sparse/0").mkdir(parents=True)
            for p in source_hashes:
                shutil.copyfile(SOURCE/p, dest/p)
            (dest/"images").symlink_to(SOURCE/"images", target_is_directory=True)
    spec = importlib.util.find_spec("fused_ssim")
    previous={}
    for path in ["stage1_camera_cpu/summary.json", "stage1_camera_gpu_tracked_guard/summary.json", "stage1_i3dgs_gpu/summary.json"]:
        p=ROOT/"runs/validation_stage01_20261007"/path
        value=read(p); previous[path]=dict(sha256=sha(p), status=value.get("status"), all_passed=value.get("all_passed"))
    write(BASE/"preflight.json", dict(status="PASS", identities=identity, criteria_sha256=sha(BASE/"criteria.json"),
          source=str(SOURCE), source_sha256=source_hashes, training_RGBs=len(manifest["frames"]),
          centered_cameras=cameras, fused_ssim_found=spec is not None, prior_stage=previous,
          source_is_copied_without_numeric_changes=True, no_GPU_used=True))
    print("CPU PRECHECK PASS",len(cameras),"centered train cameras; fused_ssim installed:",spec is not None)


def clone_cpu(value, torch):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k:clone_cpu(v,torch) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return type(value)(clone_cpu(v,torch) for v in value)
    return copy.deepcopy(value)


class Observer:
    """Observe unchanged function bytecode, with no replacement math or cameras."""
    def __init__(self, function, torch, folder, variant, stop_after=0):
        self.function=function; self.torch=torch; self.folder=folder; self.variant=variant
        self.stop_after=stop_after; self.rows=[]; self.events=[]; self.step=None; self.model=None
        self.saved=set(); self.start=time.perf_counter()
        text=inspect.getsource(function); tree=ast.parse(text); _,start=inspect.getsourcelines(function)
        self.backward_line=None; self.begin_line=None
        for node in ast.walk(tree):
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute):
                if node.value.func.attr=="backward": self.backward_line=start+node.end_lineno
                if node.value.func.attr=="update_learning_rate": self.begin_line=start+node.lineno-1
        if self.begin_line is None or self.backward_line is None:
            raise ValueError("Cannot identify exact native training observation boundaries")
        self.grad_pending=False; self.active_frame=None

    def snapshot(self, phase, step, model):
        key=f"{phase}_{step:04}"
        if key in self.saved: return
        self.saved.add(key)
        self.folder.mkdir(parents=True,exist_ok=True)
        value={"phase":phase,"iteration":step,"gaussians":clone_cpu(model.capture(),self.torch),
               "gradients":{p:clone_cpu(getattr(model,p).grad,self.torch) for p in PARAMS},
               "learning_rates":{g["name"]:g["lr"] for g in model.optimizer.param_groups},
               "rng":{"python":random.getstate(),"numpy":__import__('numpy').random.get_state(),
                      "torch":self.torch.get_rng_state(),"cuda":self.torch.cuda.get_rng_state_all()}}
        self.torch.save(value,self.folder/(key+".pth"))

    def __call__(self,frame,event,arg):
        if frame.f_code is not self.function.__code__: return None
        if event=="line":
            v=frame.f_locals
            if frame.f_lineno==self.begin_line:
                step=v.get("iteration") if self.variant!="p3" else v["step"]
                model=v["gaussians"]; self.model=model; self.active_frame=frame
                if self.step is not None and self.step in criteria()["snapshots"]:
                    self.snapshot("post",self.step,model)
                if self.step is None:
                    self.snapshot("initial",step-1,model)
                self.step=step
            # The first line event following backward's expression occurs after CUDA autograd returns.
            if self.grad_pending:
                self.grad_pending=False; model=v["gaussians"]
                camera=v.get("viewpoint_cam",v.get("camera",v.get("real")))
                loss=v["loss"]; l1=v.get("Ll1",v.get("l1"))
                self.rows.append(dict(iteration=self.step,camera=camera.image_name,loss=float(loss.item()),l1=float(l1.item()),
                                      points=len(model.get_xyz), lr={g["name"]:g["lr"] for g in model.optimizer.param_groups}))
                if self.step==1:
                    self.snapshot("backward",self.step,model)
                    # Exact tensors from each real entry, not a reconstructed camera.
                    if self.torch is not None:
                        batch={"RGB":camera.original_image,"world_view":camera.world_view_transform,
                               "full_projection":camera.full_proj_transform,"camera_center":camera.camera_center,
                               "FoVx":camera.FoVx,"FoVy":camera.FoVy,
                               "prediction":v.get("image",v.get("prediction"))}
                        self.torch.save(clone_cpu(batch,self.torch),self.folder/"first_batch.pth")
                if self.stop_after and self.step==self.stop_after:
                    os.kill(os.getpid(),signal.SIGUSR1)
            if frame.f_lineno < self.backward_line and frame.f_lineno >= self.backward_line-1:
                # Only mark the literal loss.backward() line, not a preceding loop line.
                source_line=inspect.linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip()
                if source_line=="loss.backward()": self.grad_pending=True
        if event=="return" and self.model is not None:
            self.snapshot("post",self.step,self.model)
        return self

    def instrument(self, cls):
        # Transparent wrappers preserve native method signatures/return values.
        originals={}
        for name in ("densify_and_prune","densify_and_clone","densify_and_split","prune_points","reset_opacity"):
            original=getattr(cls,name); originals[name]=original
            def wrapped(model,*args,_name=name,_original=original,**kwargs):
                caller=sys._getframe(1).f_code.co_name
                before=len(model.get_xyz); before_opacity=float(model.get_opacity.max().item())
                result=_original(model,*args,**kwargs)
                self.events.append(dict(iteration=self.step,method=_name,caller=caller,before=before,after=len(model.get_xyz),
                                        max_opacity_before=before_opacity,max_opacity_after=float(model.get_opacity.max().item())))
                return result
            setattr(cls,name,wrapped)
        return originals

    def finish(self,extra):
        write(self.folder/"trace.json",dict(rows=self.rows,events=self.events,elapsed_seconds=time.perf_counter()-self.start,**extra))


def seed(torch):
    import numpy as np
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026); torch.cuda.manual_seed_all(2026)
    torch.cuda.set_device(0); torch.backends.cudnn.benchmark=False


def worker(args):
    frozen=read(BASE/"preflight.json")
    if frozen["identities"] != identities() or read(BASE/"criteria.json")!=criteria():
        raise ValueError("Sources/options changed after criteria freeze")
    suite,arm=args.suite,args.arm
    dataset=BASE/f"{suite}_{arm}_dataset"; folder=BASE/f"{suite}_{arm}"
    trace_folder=folder/("observer_resume" if args.resume else "observer")
    output=folder/"training"
    if trace_folder.exists(): raise FileExistsError("Never overwrite prior worker evidence")
    sys.path.insert(0,str(VENDOR))
    import torch
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Requires allocated HPC A40")
    seed(torch)
    if arm=="native":
        spec=importlib.util.spec_from_file_location("independent_official_train",VENDOR/"train.py")
        native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
        parser=argparse.ArgumentParser();lp=native.ModelParams(parser);op=native.OptimizationParams(parser);pp=native.PipelineParams(parser)
        options=parser.parse_args([])
        for key,value in dict(source_path=str(dataset),model_path=str(output),resolution=1,data_device="cpu",iterations=162,
                              depths="",depth_l1_weight_init=0.,depth_l1_weight_final=0.,exposure_lr_init=0.,exposure_lr_final=0.,**SCHEDULE).items():
            setattr(options,key,value)
        if suite=="p3":
            from functools import partial
            native.Scene=partial(native.Scene,shuffle=False)  # Public Scene configuration; no p4 loader.
        function=native.training;cls=native.GaussianModel
        call=lambda:function(lp.extract(options),op.extract(options),pp.extract(options),[],[],[162],None,-1)
        extra=dict(native_FUSED_SSIM_AVAILABLE=native.FUSED_SSIM_AVAILABLE,native_SPARSE_ADAM_AVAILABLE=native.SPARSE_ADAM_AVAILABLE,
                   reference_p4_imports=[name for name in sys.modules if name=="p4" or name.startswith("p4.")],
                   official_entry=str(VENDOR/"train.py"),options=vars(op.extract(options)),shuffle=suite!="p3")
        variant="native"
    else:
        from p4 import train as project
        module=project if suite=="p1" else importlib.import_module("p4.part3.trainer")
        original_options=module._reference_options
        def diagnostic_options(*positional,**keywords):
            d,o=original_options(*positional,**keywords)
            for key,value in SCHEDULE.items(): setattr(o,key,value)
            return d,o
        module._reference_options=diagnostic_options
        cls=importlib.import_module("scene").GaussianModel
        if suite=="p1":
            options=project.make_parser().parse_args(["--dataset",str(dataset),"--output",str(output),"--iterations","162",
                       "--seed","2026","--diagnostic","--checkpoint-every","75","--checkpoint-iterations","162"]+(["--resume"] if args.resume else []))
            function=project.train;call=lambda:function(options)
        else:
            cfg=read(ROOT/"configs/part3.json")
            cfg.update(r0_iterations=160,round_iterations=1,checkpoint_every=75,training_diagnostic=True,formal=False)
            options=SimpleNamespace(dataset=dataset,output=output,seed=2026,round=0,branch="R0",parent=None,generated=None,origin=None,max_seconds=800)
            function=module.train_stage;call=lambda:function(options,cfg)
        extra=dict(project_entry=inspect.getsourcefile(function),diagnostic_option_override=SCHEDULE)
        variant=suite
    observer=Observer(function,torch,trace_folder,variant,75 if arm=="resumed" and not args.resume else 0)
    originals=observer.instrument(cls)
    sys.settrace(observer)
    try:
        call()
    finally:
        sys.settrace(None)
        for name,value in originals.items(): setattr(cls,name,value)
        observer.finish(extra)
    if arm=="native" and any(name=="p4" or name.startswith("p4.") for name in sys.modules):
        raise RuntimeError("Official reference unexpectedly imported project code")


def tensor_compare(a,b,atol,rtol,torch):
    rows=[]
    def visit(x,y,path):
        if torch.is_tensor(x):
            if not torch.is_tensor(y) or x.shape!=y.shape:
                rows.append(dict(path=path,passed=False,reason="shape/type"));return
            x=x.detach().cpu();y=y.detach().cpu()
            delta=(x.double()-y.double()).abs(); bound=atol+rtol*y.double().abs()
            rows.append(dict(path=path,passed=bool((delta<=bound).all()),max_abs=float(delta.max()) if delta.numel() else 0.,
                             rmse=float((delta.square().mean()).sqrt()) if delta.numel() else 0.,exact=torch.equal(x,y)))
        elif isinstance(x,dict):
            if x.keys()!=y.keys():rows.append(dict(path=path,passed=False,reason="keys"));return
            for k in x:visit(x[k],y[k],path+"/"+str(k))
        elif isinstance(x,(tuple,list)):
            if len(x)!=len(y):rows.append(dict(path=path,passed=False,reason="length"));return
            for i,(xx,yy) in enumerate(zip(x,y)):visit(xx,yy,path+"/"+str(i))
        else:
            import numpy as np
            if isinstance(x,np.ndarray): passed=np.array_equal(x,y)
            elif isinstance(x,float):passed=abs(x-y)<=atol+rtol*abs(y)
            else:passed=x==y
            rows.append(dict(path=path,passed=bool(passed)))
    visit(a,b,"")
    return dict(passed=all(row["passed"] for row in rows),items=rows)


def compare(suite):
    import torch
    def load(arm,phase,step,resume=False):
        path=BASE/f"{suite}_{arm}"/("observer_resume" if resume else "observer")/f"{phase}_{step:04}.pth"
        return torch.load(path,map_location="cpu",weights_only=False)
    def trace(arm,resume=False):
        return read(BASE/f"{suite}_{arm}"/("observer_resume" if resume else "observer")/"trace.json")
    native=trace("native");cont=trace("continuous");split=trace("resumed");restored=trace("resumed",True)
    last=162 if suite=="p1" else 160;c=criteria(); checks={}
    batches=[torch.load(BASE/f"{suite}_{arm}/observer/first_batch.pth",map_location="cpu",weights_only=False) for arm in ("continuous","native")]
    checks["first_batch_RGB_exact"]=tensor_compare(batches[0]["RGB"],batches[1]["RGB"],0,0,torch)
    checks["first_batch_camera_render"]=tensor_compare(batches[0],batches[1],c["tensor_abs"],c["tensor_rtol"],torch)
    for phase,step in [("initial",0),("backward",1),("post",1),("post",160),("post",last)]:
        a=load("continuous",phase,step);b=load("native",phase,step)
        for field in (["gaussians","gradients","learning_rates"] if phase=="backward" else ["gaussians","learning_rates"]):
            checks[f"native_{phase}_{step}_{field}"]=tensor_compare(a[field],b[field],c["tensor_abs"] if step<=1 else c["short_tensor_abs"],c["tensor_rtol"] if step<=1 else c["short_tensor_rtol"],torch)
    def sequence(rows):return [(r["iteration"],r["camera"]) for r in rows if r["iteration"]<=last]
    checks["native_camera_sequence"]=dict(passed=sequence(native["rows"])==sequence(cont["rows"]))
    checks["resume_camera_sequence"]=dict(passed=sequence(cont["rows"])==sequence(split["rows"]+restored["rows"]))
    def eventseq(events):return [(e["iteration"],e["method"],e["before"],e["after"]) for e in events if e["iteration"]<=last]
    checks["native_density_sequence"]=dict(passed=eventseq(native["events"])==eventseq(cont["events"]))
    checks["resume_density_sequence"]=dict(passed=eventseq(cont["events"])==eventseq(split["events"]+restored["events"]))
    before=load("resumed","post",75);after=load("resumed","initial",75,True)
    for field in ("gaussians","rng"):
        checks["restore_exact_"+field]=tensor_compare(after[field],before[field],0,0,torch)
    a=load("resumed","post",last,True);b=load("continuous","post",last)
    for field in ("gaussians","rng"):
        checks["resume_final_"+field]=tensor_compare(a[field],b[field],c["short_tensor_abs"] if field=="gaussians" else 0,c["short_tensor_rtol"] if field=="gaussians" else 0,torch)
    deltas=[abs(a["loss"]-b["loss"]) for a,b in zip(native["rows"],cont["rows"]) if a["iteration"]<=last]
    checks["first_loss"]=dict(passed=deltas[0]<=c["loss_abs"],abs_delta=deltas[0])
    checks["learning_rates"]=dict(passed=all(a["lr"]==b["lr"] for a,b in zip(native["rows"],cont["rows"]) if a["iteration"]<=last))
    events=cont["events"]
    coverage=dict(actual_additions=any(e["after"]>e["before"] for e in events if e["method"] in ("densify_and_clone","densify_and_split")),
                  actual_pruning=any(e["after"]<e["before"] for e in events if e["method"]=="prune_points" and e["caller"]=="densify_and_prune"),
                  opacity_reset=any(e["method"]=="reset_opacity" and e["max_opacity_after"]<=.010001 for e in events),
                  resume_at75=restored["rows"][0]["iteration"]==76, official_reference_no_project_import=not native["reference_p4_imports"])
    status="PASS" if all(v["passed"] for v in checks.values()) and all(coverage.values()) else "FAIL" if not all(v["passed"] for v in checks.values()) else "UNVERIFIED_COVERAGE"
    result=dict(status=status,suite=suite,checks=checks,coverage=coverage,max_short_loss_abs_delta=max(deltas),
                native_optional_flags={k:v for k,v in native.items() if k.startswith("native_")},scope=c["scope"])
    write(BASE/f"{suite}_comparison.json",result);print(status,suite,coverage)
    return status


def run_suite(suite):
    started=time.monotonic()
    jobs=[("native",False),("continuous",False),("resumed",False),("resumed",True)]
    for arm,resume in jobs:
        remaining=840-(time.monotonic()-started)
        if remaining<20:raise TimeoutError("Bounded suite budget exhausted; do not auto-retry")
        command=[sys.executable,"-B",str(Path(__file__).resolve()),"--mode","worker","--suite",suite,"--arm",arm]+(["--resume"] if resume else [])
        folder=BASE/f"{suite}_{arm}";folder.mkdir(parents=True,exist_ok=True)
        path=folder/("process_resume.log" if resume else "process.log")
        with path.open("x") as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining,env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
    return compare(suite)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("prepare","worker","gpu","compare"),required=True)
    parser.add_argument("--suite",choices=("p1","p3"),default="p1")
    parser.add_argument("--arm",choices=("native","continuous","resumed"))
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.mode=="prepare":prepare()
    elif args.mode=="worker":worker(args)
    elif args.mode=="gpu":return 0 if run_suite(args.suite)=="PASS" else 2
    else:return 0 if compare(args.suite)=="PASS" else 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
