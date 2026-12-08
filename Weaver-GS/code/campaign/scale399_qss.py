"""Scale399 Frame contracts and adapters. No Slurm submission, no import-time compute.

The successful Frame head/feature/label implementation is reused; only manifests
and the per-camera selector replace the old four-scene/path constants. Training
labels are never passed to the inference interface. All publication is atomic.
"""
from __future__ import annotations
import contextlib
import hashlib
import json
import math
import os
import random
from pathlib import Path

MODES = ("normal", "reverse", "nonuniform")
POLICY = "fixed_W0_1000_three_mode_reference_trajectory"
IDENTITY_FIELDS = ("scene", "view", "parent_sha256", "adapter_sha256", "mode",
                   "camera_manifest_sha256", "references_sha256", "seed",
                   "sampling_steps", "preprocessing_sha256", "resolution",
                   "frames", "repair_updates", "reference_trajectory_sha256")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def checked(pointer):
    path = Path(pointer["path"])
    if path.stat().st_size != pointer["bytes"] or digest(path) != pointer["sha256"]:
        raise ValueError(f"Artifact changed: {path}")
    return path


def pointer(path):
    path = Path(path)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=digest(path))


def require_execution(spec_path, key):
    """Prepared specifications cannot execute just because a GPU is visible."""
    authorization = os.environ.get("SCALE399_EXECUTION_AUTHORIZATION")
    if not os.environ.get("SLURM_JOB_ID") or not authorization:
        raise RuntimeError("No authorized Scale399 allocation")
    receipt = read(authorization)
    if receipt.get("status") != "AUTHORIZED" or digest(spec_path) not in receipt.get(key, []):
        raise PermissionError("This exact specification has not been authorized")
    return receipt


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def cache_lease(folder):
    """Exclusive publication lease; never steals another account's active lock.

    A stale lease after SIGKILL requires explicit diagnosis/removal by the
    controller; neither timeout nor a missing completion implies it is stale.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".writer.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, json.dumps(dict(pid=os.getpid(), job=os.environ.get("SLURM_JOB_ID"))).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink()


def cache_key(identity):
    missing = set(IDENTITY_FIELDS) - set(identity)
    if missing:
        raise ValueError(f"Incomplete cache identity: {sorted(missing)}")
    if identity["view"] not in (3, 6, 9) or identity["repair_updates"] != 1000:
        raise ValueError("Only new 1000-step models and 3/6/9-view are valid")
    if identity["mode"] not in MODES or identity["sampling_steps"] != 50:
        raise ValueError("Generation protocol changed")
    if list(identity["resolution"]) != [480, 720] or identity["frames"] != 49:
        raise ValueError("Generation dimensions changed")
    for name in ("parent_sha256", "adapter_sha256", "camera_manifest_sha256",
                 "references_sha256", "preprocessing_sha256", "reference_trajectory_sha256"):
        if len(identity[name]) != 64 or any(x not in "0123456789abcdef" for x in identity[name]):
            raise ValueError(f"Not a SHA256 identity: {name}")
    return canonical_hash({key: identity[key] for key in IDENTITY_FIELDS})


def exact_candidates(target_ids, mode_ids):
    from native_join_correspondence import exact_join_candidates
    return exact_join_candidates(target_ids, mode_ids)


def decisions(target_ids, mode_ids, scores=None, *, method="QSS_Frame", seed=43, context=""):
    """Frame argmax or uniform per-camera random, never a segment randomizer.

    Missing Nonuniform cameras are masked, not matched by sequence index.
    The local RNG never changes the native GS optimizer's random sequence.
    """
    mapping = exact_candidates(target_ids, mode_ids)
    if method not in ("QSS_Frame", "Random_Frame"):
        raise ValueError(method)
    if method == "Random_Frame" and scores is not None:
        raise ValueError("Random baseline must not read scorer predictions")
    if method == "QSS_Frame" and (scores is None or len(scores) != len(mapping)):
        raise ValueError("Missing camera scores")
    rng = random.Random(int(hashlib.sha256(f"{seed}:{context}".encode()).hexdigest()[:16], 16))
    rows = []
    for t, available in enumerate(mapping):
        if scores is None:
            by_mode = {mode: None for mode in MODES if mode in available}
            chosen = rng.choice(list(by_mode))
        else:
            if len(scores[t]) != len(MODES):
                raise ValueError("Nonfinite or malformed available-candidate score")
            by_mode = {mode: float(scores[t][i]) for i, mode in enumerate(MODES) if mode in available}
            if not all(math.isfinite(value) for value in by_mode.values()):
                raise ValueError("Nonfinite or malformed available-candidate score")
            chosen = max(by_mode, key=by_mode.__getitem__)
        rows.append(selection_record(target_ids[t], available, chosen, by_mode))
    return rows


def selection_record(camera_id, indices, mode, scores):
    """Keep mode order and source-frame indices in every per-camera receipt."""
    return dict(camera_id=camera_id, mode=mode, source_frame=indices[mode],
                score=scores[mode], all_scores=scores, candidate_indices=indices,
                available=list(scores), selection_granularity="physical_camera")


def verify_inference_packet(packet):
    # Explicit schema prevents future train packets (including hidden labels)
    # from being silently repurposed as deployment scorer inputs.
    allowed = {"vectors", "available", "camera_ids", "candidate_indices", "features_use_GT",
               "pixels_modified", "sources", "identity", "parent_iteration"}
    unknown = set(packet) - allowed
    if unknown or packet.get("features_use_GT") is not False or packet.get("pixels_modified") is not False:
        raise ValueError(f"Non-inference feature packet: {sorted(unknown)}")
    if not {"vectors", "available", "camera_ids", "identity"} <= set(packet):
        raise ValueError("Incomplete inference packet")


def build_features(extractor, rgb, defects, refs, cameras, mapping, parent_iteration,
                   *, endpoint_reference_ids, allowed_reference_ids):
    """Exact successful descriptor math; no target GT argument exists."""
    if len(endpoint_reference_ids) != 2 or not set(endpoint_reference_ids) <= set(allowed_reference_ids):
        raise ValueError("Endpoint references are not allowed sparse inputs")
    from qss_features import build
    raw = build(extractor, rgb, defects, refs, cameras, mapping, parent_iteration)
    # Original build may also compute old patch/DP diagnostics. Frame consumes
    # the exact original vectors; those unused diagnostics never enter scoring.
    return {k: raw[k] for k in ("vectors", "available", "candidate_indices", "features_use_GT", "pixels_modified")}


def score_packet(packet, state, device="cuda"):
    import torch
    from qss_model import QualityHead, predict_scores
    verify_inference_packet(packet)
    if state.get("architecture") != "3848-128-GELU-32-GELU-1" or state.get("repair_updates") != 1000:
        raise ValueError("Incorrect scorer/model provenance")
    if state["adapter_sha256"] != packet["identity"]["adapter_sha256"]:
        raise ValueError("Scorer was not trained for this W0")
    model = QualityHead().to(device)
    model.load_state_dict(state["state"], strict=True)
    model.eval()
    scores = predict_scores(model, packet["vectors"], state["mean"], state["std"],
                            state.get("input_mask"), device=device)
    mask = packet["available"]
    if scores.shape != mask.shape or not torch.isfinite(scores[mask]).all():
        raise ValueError("Invalid scorer predictions")
    scores[~mask] = -float("inf")
    return scores


def select_bundle(bundle_path, output, method, scorer=None, device="cpu", *, selector=None):
    """Select an immutable path bundle. Native camera classes must be registered.

    Bundle fields: identity_base, sources(mode→pointer), target_rows(pointer),
    target_camera_ids, feature_packet(pointer, QSS only), parent(pointer),
    allowed_reference_ids, reference_ids, trajectory_policy, round, clip, seed.
    Each candidate contains rgb[T,H,W,C], camera_ids and exact full identity.
    """
    import torch
    from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_torch
    bundle = read(bundle_path)
    if bundle["trajectory_policy"] != POLICY:
        raise ValueError("Candidate feedback protocol changed")
    if not set(bundle["reference_ids"]) <= set(bundle["allowed_reference_ids"]):
        raise ValueError("Forbidden target/reference access")
    base = bundle["identity_base"]
    checked(bundle["parent"])
    if base["parent_sha256"] != bundle["parent"]["sha256"]:
        raise ValueError("Wrong reference GS parent")
    request = dict(bundle=pointer(bundle_path), method=method, scorer=scorer, seed=bundle["seed"],
                   head_device=device if method=="QSS_Frame" else None)
    output = Path(output)
    with cache_lease(output):
        gate = output / "complete.json"
        if gate.exists():
            receipt = read(gate)
            if receipt["request"] != request or receipt["status"] != "PASS":
                raise ValueError("Selection destination already contains a different experiment")
            checked(receipt["selected"])
            return receipt
        saved = {m: torch.load(checked(bundle["sources"][m]), map_location="cpu", weights_only=False) for m in MODES}
        for m, value in saved.items():
            expected = dict(base, mode=m)
            if "candidate_receipts" in bundle:
                # Original triple generator cache schema is retained exactly.
                # A sidecar binds the larger dependency key without rewriting RGB.
                receipt = read(checked(bundle["candidate_receipts"][m]))
                if receipt["cache"] != bundle["sources"][m] or cache_key(receipt["identity"]) != cache_key(expected):
                    raise ValueError(f"Candidate source mismatch: {m}")
                legacy = value["identity"]
                if legacy["parent"] != base["parent_sha256"] or legacy["adapter"] != base["adapter_sha256"] or legacy["seed"] != base["seed"] or legacy["mode"] != m:
                    raise ValueError("Legacy source bytes disagree with extended provenance")
                if value["camera_ids"] != receipt["camera_ids"]:
                    raise ValueError("Actual native camera IDs differ from registered IDs")
            elif cache_key(value["identity"]) != cache_key(expected):
                raise ValueError(f"Candidate source mismatch: {m}")
            if list(value["rgb"].shape) != [49, 480, 720, 3] or not torch.isfinite(value["rgb"]).all():
                raise ValueError("Invalid native RGB candidate")
        targets = bundle["target_camera_ids"]
        mode_ids = {m: value["camera_ids"] for m, value in saved.items()}
        scores = None
        if method == "QSS_Frame":
            if scorer is None:
                raise ValueError("QSS needs a verified scorer pointer")
            packet = torch.load(checked(bundle["feature_packet"]), map_location="cpu", weights_only=False)
            state = torch.load(checked(scorer), map_location="cpu", weights_only=False)
            if packet["camera_ids"] != targets or packet["sources"] != bundle["sources"]:
                raise ValueError("Feature packet belongs to different candidates")
            if packet["identity"] != base:
                raise ValueError("Feature provenance changed")
            scores = score_packet(packet, state, device=device).tolist()
        elif scorer is not None:
            raise ValueError("Random selection must not load a scorer")
        select_frames = decisions if selector is None else selector
        selected = select_frames(targets, mode_ids, scores, method=method, seed=bundle["seed"],
                                 context=f"{base['scene']}:{base['view']}:{bundle['round']}:{bundle['clip']}")
        containers = torch.load(checked(bundle["target_rows"]), map_location="cpu", weights_only=False)["data"]
        if [x["camera_id"] for x in containers] != targets:
            raise ValueError("Target camera containers do not match target manifest")
        rows = []
        for container, decision in zip(containers, selected):
            m, i = decision["mode"], decision["source_frame"]
            row = {k: v for k, v in container.items() if k not in ("image", "mode", "variants", "fused", "confidence")}
            row.update(image=saved[m]["rgb"][i].clone(), mode=m)
            if not torch.equal(row["image"], saved[m]["rgb"][i]):
                raise ValueError("Selection altered source pixels")
            rows.append(row)
        ptr = atomic_torch(output / "selected.pt", dict(data=rows, original_pixels_exact=True, GT_used=False,
                                                      sources=bundle["sources"]))
        receipt = dict(status="PASS", request=request, selected=ptr, decisions=selected,
                       candidate_parent=bundle["parent"], target_camera_ids=targets, sources=bundle["sources"],
                       original_pixels_exact=True, GT_used=False, policy=POLICY, frames=len(rows))
        atomic_json(gate, receipt)
        return receipt


def train_frame(packet_pointers, output, *, train_scenes, validation_scenes,
                adapter_sha256, seed=20261106, device="cuda", ablation="full"):
    """Original QualityHead/ranking optimization; no DP search or new backbone.

    Inputs are prepared train-only packets. Validation is disjoint by scene;
    stats are fitted on train packets only. Offline input ablations train a new
    head with those channels excluded in BOTH fitting and later prediction.
    """
    import copy
    import torch
    from qss_model import QualityHead, pairwise_loss
    from qss_core import ranking_target
    from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_torch
    if set(train_scenes) & set(validation_scenes) or not train_scenes or not validation_scenes:
        raise ValueError("Invalid scene-isolated scorer split")
    if ablation not in ("full", "no_reference", "no_defect", "no_camera", "rgb_only", "lpips_only"):
        raise ValueError(ablation)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    packets = [torch.load(checked(p), map_location="cpu", weights_only=False) for p in packet_pointers]
    for p in packets:
        expected_split = "train" if p["scene"] in train_scenes else "validation" if p["scene"] in validation_scenes else None
        if p["subset"] != expected_split or expected_split is None or p["features_use_GT"]:
            raise ValueError("Scorer scene/GT leakage")
        if p["identity"]["adapter_sha256"] != adapter_sha256 or p["identity"]["repair_updates"] != 1000:
            raise ValueError("Old or wrong repairer in scorer training")
        if tuple(p["vectors"].shape) != (49,3,3848) or tuple(p["available"].shape) != (49,3) or tuple(p["labels"].shape) != (49,3,2):
            raise ValueError("Malformed original Frame training packet")
        if not torch.isfinite(p["vectors"][p["available"]]).all() or not torch.isfinite(p["labels"][1:48][p["available"][1:48]]).all():
            raise ValueError("Nonfinite training/validation features or available labels")
    tr = [p for p in packets if p["subset"] == "train"]
    va = [p for p in packets if p["subset"] == "validation"]
    if {p["scene"] for p in tr} != set(train_scenes) or {p["scene"] for p in va} != set(validation_scenes):
        raise ValueError("Incomplete scorer scene coverage")
    for p in packets:
        if p["view"] not in (3, 6, 9) or p["parent_iteration"] not in (7000, 17000, 27000):
            raise ValueError("Incorrect sparse/stage coverage")
    expected = {(s, v, stage) for s in list(train_scenes) + list(validation_scenes) for v in (3, 6, 9) for stage in (7000, 17000, 27000)}
    if {(p["scene"], p["view"], p["parent_iteration"]) for p in packets} != expected:
        raise ValueError("Scorer must cover every scene/view/stage")
    labels = torch.cat([p["labels"][1:48][p["available"][1:48]] for p in tr])
    if not torch.isfinite(labels).all():
        raise ValueError("Nonfinite GT ranking label")
    scales = labels.std(0).clamp_min(1e-6)
    keep = torch.ones(3848)
    if ablation == "no_reference": keep[1536:2304] = 0
    if ablation == "no_defect": keep[768:1536] = 0; keep[2304:3072] = 0
    if ablation == "no_camera": keep[3840:] = 0
    x = torch.cat([p["vectors"][1:48][p["available"][1:48]] for p in tr])
    mean, std = x.mean(0), x.std(0).clamp_min(.01)
    def table(group):
        counts = {s: sum(p["scene"] == s for p in group) for s in {p["scene"] for p in group}}
        aa, bb, yy, ww = [], [], [], []
        for p in group:
            for t in range(1, 48):
                for j in range(3):
                    for k in range(j):
                        if not (p["available"][t, j] and p["available"][t, k]): continue
                        a, b = p["labels"][t, j].tolist(), p["labels"][t, k].tolist()
                        if ablation in ("rgb_only", "lpips_only"):
                            z = 0 if ablation == "rgb_only" else 1
                            delta = (b[z] - a[z]) / float(scales[z])
                            y, w = (1. if delta > 0 else -1.), min(1., abs(delta))
                        else: y, w = ranking_target(a, b, scales.tolist())
                        if w <= 0: continue
                        aa.append(p["vectors"][t, j]); bb.append(p["vectors"][t, k]); yy.append(y); ww.append(w / counts[p["scene"]])
        if len(yy) < 100: raise ValueError("Insufficient valid rankings")
        return [((torch.stack(z)-mean)/std*keep).to(device) for z in (aa, bb)] + [torch.tensor(z, device=device) for z in (yy, ww)]
    a, b, y, w = table(tr)
    av, bv, yv, wv = table(va)
    model = QualityHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    best, epoch_best, best_state, history = float("inf"), 0, None, []
    output = Path(output)
    with cache_lease(output):
        if (output / "complete.json").exists(): raise ValueError("Scorer already completed; do not retrain")
        for epoch in range(1, 201):
            model.train()
            for ids in torch.randperm(len(y), device=device).split(512):
                optimizer.zero_grad(set_to_none=True)
                loss = pairwise_loss(model(a[ids]), model(b[ids]), y[ids], w[ids])
                if not torch.isfinite(loss): raise ValueError("Nonfinite scorer loss")
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            model.eval()
            with torch.no_grad(): value = float(pairwise_loss(model(av), model(bv), yv, wv))
            if not math.isfinite(value): raise ValueError("Nonfinite validation loss")
            history.append(dict(epoch=epoch, validation_loss=value))
            if value < best - 1e-5:
                best, epoch_best, best_state = value, epoch, copy.deepcopy(model.state_dict())
            atomic_json(output / "progress.json", dict(status="TRAINING", epoch=epoch, maximum_epochs=200,
                        best_epoch=epoch_best, validation_loss=value, best_validation_loss=best,
                        early_stop_patience=20, ablation=ablation))
            if epoch - epoch_best >= 20: break
        model.load_state_dict(best_state)
        state = dict(state={k:v.cpu() for k,v in model.state_dict().items()}, mean=mean, std=std, scales=scales,
                     input_mask=keep, architecture="3848-128-GELU-32-GELU-1", repair_updates=1000,
                     adapter_sha256=adapter_sha256, train_scenes=train_scenes, validation_scenes=validation_scenes,
                     seed=seed, sources=packet_pointers, ablation=ablation, selection="per_camera_argmax")
        ptr = atomic_torch(output / "model.pt", state)
        diagnostic = scorer_diagnostics(model, va, state, device=device)
        atomic_json(output / "diagnostic.json", diagnostic)
        result = dict(status="PASS", model=ptr, epochs=len(history), best_epoch=epoch_best, history=history,
                      ablation=ablation, new_reconstruction_authorized=False, GT_in_features=False,
                      backbone_frozen=True, repairer_frozen=True, DP_calibration=False, device=str(device),
                      diagnostic=pointer(output / "diagnostic.json"))
        atomic_json(output / "complete.json", result)
        return result


def scorer_diagnostics(model, packets, state, device="cpu"):
    """Offline labels only: never called for virtual-camera deployment packets."""
    import statistics
    from collections import defaultdict
    import torch
    from qss_core import ranking_target
    from qss_model import predict_scores
    rows = []
    model.eval()
    for packet in packets:
        if packet["scene"] not in state["validation_scenes"] or packet["subset"] != "validation":
            raise ValueError("Diagnostics may only read the declared scorer validation split")
        if packet["scene"] in state["train_scenes"] or packet["features_use_GT"]:
            raise ValueError("Validation scope/feature leakage")
        scores = predict_scores(model, packet["vectors"], state["mean"], state["std"],
                                state["input_mask"], device=device)
        truth = packet["labels"]
        scales = state["scales"].tolist()
        rows_by_camera = []
        pairs, pair_sum = 0, 0.
        predicted, quality = [], []
        for t in range(1, 48):
            available = [m for m in range(len(MODES)) if packet["available"][t, m]]
            if not available:
                raise ValueError("Validation target has no real candidate")
            errors = {m: float((truth[t, m] / state["scales"]).mean()) for m in available}
            if not all(math.isfinite(value) for value in errors.values()):
                raise ValueError("Nonfinite offline target")
            chosen = max(available, key=lambda m: float(scores[t, m]))
            oracle = min(errors.values())
            for index, m in enumerate(available):
                predicted.append(float(scores[t, m]))
                quality.append(-errors[m])
                for n in available[:index]:
                    label, weight = ranking_target(truth[t, m].tolist(), truth[t, n].tolist(), scales)
                    if weight <= 0:
                        continue
                    margin = label * float(scores[t, m] - scores[t, n])
                    pairs += 1
                    if margin > 0:
                        pair_sum += 1
                    elif margin == 0:
                        pair_sum += .5
            rows_by_camera.append(dict(camera_id=packet["camera_ids"][t], selected_mode=MODES[chosen],
                top1=float(abs(errors[chosen]-oracle)<=1e-12), regret=errors[chosen]-oracle,
                rgb_mae=float(truth[t,chosen,0]),lpips_vgg=float(truth[t,chosen,1]),
                random_rgb_mae=float(truth[t,available,0].mean()), random_lpips_vgg=float(truth[t,available,1].mean()),
                oracle_normalized_error=oracle,selected_normalized_error=errors[chosen],
                GT_edge_abs_error=float(abs(packet["blur"][t,chosen]-packet["gt_blur"][t]))))
        a,b=torch.tensor(predicted,dtype=torch.float64),torch.tensor(quality,dtype=torch.float64)
        pearson=float(torch.corrcoef(torch.stack([a,b]))[0,1]) if float(a.std())>0 and float(b.std())>0 else None
        fields=("top1","regret","rgb_mae","lpips_vgg","random_rgb_mae","random_lpips_vgg","oracle_normalized_error","selected_normalized_error","GT_edge_abs_error")
        mean={key:statistics.mean(r[key] for r in rows_by_camera) for key in fields}
        mean["pairwise_accuracy"] = pair_sum/pairs if pairs else None
        mean["score_negative_quality_pearson"] = pearson
        rows.append(dict(scene=packet["scene"],view=packet["view"],stage=packet["parent_iteration"],pair=packet["pair"],
            comparable_pairs=pairs,mean=mean,cameras=rows_by_camera,
            selection_proportions={m:sum(x["selected_mode"]==m for x in rows_by_camera)/len(rows_by_camera) for m in MODES}))
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["scene"]].append(row["mean"])
    if set(by_scene) != set(state["validation_scenes"]):
        raise ValueError("Diagnostic validation scene coverage changed")

    def mean_metrics(records):
        result = {}
        for key in records[0]:
            values = [record[key] for record in records if record[key] is not None]
            result[key] = statistics.mean(values) if values else None
        return result

    scene_means = {scene: mean_metrics(records) for scene, records in by_scene.items()}
    summary = mean_metrics(list(scene_means.values()))
    return dict(status="PASS",scope="scene-isolated validation used for early stopping; not independent final test",
                ablation=state["ablation"],GT_scope="offline exact-real-camera training-pool labels only",
                no_deployment_GT=True,scene_equal_mean=summary,per_scene=scene_means,per_pair=rows)
