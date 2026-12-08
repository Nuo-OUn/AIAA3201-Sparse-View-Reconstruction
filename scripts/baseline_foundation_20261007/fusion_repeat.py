"""Native C0 repeat and isolated pseudo-RNG candidate controls. Never merges."""
import argparse
import ast
import copy
import gc
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import sys
from types import SimpleNamespace
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import fusion_checks as base
OUT = ROOT / "runs/baseline_foundation_20261007/fusion/repeat_v1"


def prepare():
    import torch
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for scene in base.SCENES:
        parent = ROOT / "runs/part3" / scene / "seed2026/R0/checkpoints/latest.pth"
        state = torch.load(parent, map_location="cpu", weights_only=False)
        sequences = {}
        for mode in ("C0", "old_C1", "candidate_C1"):
            real = random.Random(); real.setstate(state["rng"]["python"])
            pseudo = random.Random(2026 + 1000003 + 1)
            queue = list(state["remaining_camera_indices"]); pq = []; names = []
            for step in range(7001, 7101):
                if not queue: queue.extend(range(len(state["camera_order"])))
                names.append(state["camera_order"][queue.pop(real.randint(0, len(queue) - 1))])
                if mode != "C0" and step % 4 == 0:
                    if not pq: pq.extend(range(8))
                    prng = pseudo if mode == "candidate_C1" else real
                    pq.pop(prng.randint(0, len(pq) - 1))
            sequences[mode] = names
        mismatch = [7001+i for i,(a,b) in enumerate(zip(sequences["C0"], sequences["old_C1"])) if a != b]
        rows.append({"scene": scene, "R0_sha256": base.sha(parent), "first_old_real_sequence_divergence": mismatch[0] if mismatch else None,
                     "candidate_real_sequence_identical_to_C0": sequences["C0"] == sequences["candidate_C1"], "sequences": sequences})
    base.save(OUT / "criteria.json", {"purpose": "Localize preexisting tolerance failures without changing old criteria or verdicts",
              "native_repeat": "same original C0 trainer, same R0 and fixed protocol, compare first-step gradients and end states descriptively",
              "frozen_gradient_adam_gate": "exact state equality from identical supplied gradient tensors",
              "candidate_gate": "same real camera sequence/global RNG as C0, saved pseudo RNG restored on same-stage continuation",
              "candidate_parent_policy": "Explicit allow_legacy_parent required; same-stage old checkpoint rejected; new round resets pseudo seed to seed+1000003+round",
              "original_validator_sha256": base.sha(Path(base.__file__)), "candidate_sha256": base.sha(Path(__file__).with_name("fusion_candidate_trainer.py")),
              "no_old_threshold_change": True, "not_merged": True})
    base.save(OUT / "cpu_sampling_regression.json", {"rows": rows, "all_candidate_passed": all(x["candidate_real_sequence_identical_to_C0"] for x in rows)})
    print(json.dumps({"status": "PREPARED", "out": str(OUT)}))


def gpu():
    import torch
    import p4.train as train
    import p4.part3.trainer as original
    from p4.part3 import config
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Slurm GPU required")
    criteria = base.read(OUT / "criteria.json")
    candidate_path = Path(__file__).with_name("fusion_candidate_trainer.py")
    if base.sha(candidate_path) != criteria["candidate_sha256"] or base.sha(Path(base.__file__)) != criteria["original_validator_sha256"]:
        raise ValueError("Frozen validation source changed")
    spec = importlib.util.spec_from_file_location("isolated_fusion_candidate", candidate_path)
    candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)
    backend, cfg = train.load_backend(), config()
    parsed = ast.parse(Path(base.__file__).read_text())
    helper = next(n for n in ast.walk(parsed) if isinstance(n, ast.FunctionDef) and n.name == "actual_stage")
    source = ast.unparse(helper).replace("max_seconds=600", "max_seconds=600, allow_legacy_parent=True")
    started = time.perf_counter(); rows = []
    for scene in base.SCENES:
        scene_out = OUT / scene; scene_out.mkdir()
        dataset = base.cloned_dataset(scene, scene_out)
        parent = ROOT / "runs/part3" / scene / "seed2026/R0/checkpoints/latest.pth"
        pseudo = base.copied_pseudo(scene, "C1", scene_out / "fixed_pseudo")
        def call(module, name, branch, gen, steps):
            env = dict(globals(), trainer=module, backend=backend, cfg=cfg, scene_out=scene_out, dataset=dataset,
                       parent=parent, torch=torch, train=train)
            exec(compile(source, str(Path(base.__file__)) + "#actual_stage", "exec"), env)
            sampler = module.next_camera_index; picked = []
            def observe(queue, count):
                value = sampler(queue, count); picked.append(value); return value
            module.next_camera_index = observe
            try:
                state, events, status = env["actual_stage"](name, branch, gen, steps)
            finally:
                module.next_camera_index = sampler
            return state, events, picked
        a = call(original, "native_A", "C0", None, 4)
        b = call(original, "native_B", "C0", None, 4)
        repeat = {"state": base.compare(torch, a[0]["gaussians"], b[0]["gaussians"]),
                  "per_step_gradients": [base.compare(torch, x, y) for x,y in zip(a[1],b[1])],
                  "same_real_indices": a[2] == b[2], "rng": base.compare(torch, a[0]["rng"], b[0]["rng"])}
        old = torch.load(parent, map_location="cpu", weights_only=False)
        fixed = []
        for _ in range(2):
            _, opt = train._reference_options(backend, SimpleNamespace(dataset=dataset, output=scene_out, iterations=13000, white_background=False))
            model = backend.GaussianModel(3)
            model._exposure = torch.nn.Parameter(torch.eye(3,4,device="cuda")[None].repeat(len(old["camera_order"]),1,1),requires_grad=False)
            model.pretrained_exposures = None
            model.restore(train._restore_gaussian_parameters(torch, old["gaussians"]), opt)
            model.update_learning_rate(7001)
            for g in model.optimizer.param_groups:
                gradient = a[1][0]["gradients"][g["name"]]
                g["params"][0].grad = gradient.to("cuda").clone() if gradient is not None else None
            model.optimizer.step()
            def cpu(x):
                if torch.is_tensor(x): return x.detach().cpu().clone()
                if isinstance(x,dict): return {k:cpu(v) for k,v in x.items()}
                if isinstance(x,(list,tuple)): return type(x)(cpu(v) for v in x)
                return x
            fixed.append(cpu(model.capture()))
            del model
        c0 = call(candidate, "candidate_C0", "C0", None, 8)
        c1 = call(candidate, "candidate_C1", "C1", pseudo, 8)
        r1 = call(candidate, "candidate_resume", "C1", pseudo, 4)
        r2 = call(candidate, "candidate_resume", "C1", pseudo, 4)
        candidate_checks = {"C0_C1_real_indices_equal": c0[2] == c1[2], "indices_C0": c0[2], "indices_C1": c1[2],
                            "C0_C1_global_rng_equal": base.compare(torch, c0[0]["rng"], c1[0]["rng"])["exact"],
                            "resume_real_indices_equal": c1[2] == r1[2]+r2[2],
                            "resume_pseudo_rng_equal": c1[0]["pseudo_rng_state"] == r2[0]["pseudo_rng_state"],
                            "resume_pseudo_queue_equal": c1[0]["remaining_pseudo_indices"] == r2[0]["remaining_pseudo_indices"]}
        rows.append({"scene": scene, "native_repeat": repeat, "frozen_gradient_adam_exact": base.compare(torch, fixed[0], fixed[1]), "candidate_sampling": candidate_checks})
        del a,b,c0,c1,r1,r2,fixed; gc.collect();torch.cuda.empty_cache()
    gates = [x["frozen_gradient_adam_exact"]["exact"] and all(v for k,v in x["candidate_sampling"].items() if k.endswith("equal")) for x in rows]
    base.save(OUT / "summary.json", {"status": "PASS" if all(gates) else "FAIL", "valid_scope": "localization and isolated candidate sampling contracts only; prior gpu_v1 failures unchanged", "rows": rows,
                                    "old_source_changed": False, "candidate_merged": False,"seconds":time.perf_counter()-started,"slurm_job_id":os.environ["SLURM_JOB_ID"]})
    print(json.dumps({"status":"PASS" if all(gates) else "FAIL","seconds":time.perf_counter()-started}))


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("prepare","gpu"),required=True);a=p.parse_args()
    prepare() if a.mode=="prepare" else gpu()
