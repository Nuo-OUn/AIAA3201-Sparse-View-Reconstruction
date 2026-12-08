"""Change only the selection decision; reuse original byte/camera validation."""
from functools import partial
from pathlib import Path

from scale399_qss import MODES, atomic_json, checked, decisions as original_decisions
from scale399_qss import exact_candidates, pointer, read, selection_record
from paper_controls_policy import VARIANTS


def choose(variant, target_ids, mode_ids, scores=None, *, method="Random_Frame", seed=43, context=""):
    if variant not in VARIANTS or method != "Random_Frame" or scores is not None or seed != 43:
        raise ValueError("Unexpected control selection input")
    selection_seed = VARIANTS[variant]
    if selection_seed is not None:
        return original_decisions(target_ids, mode_ids, method=method, seed=selection_seed, context=context)

    rows = []
    for target, indices in zip(target_ids, exact_candidates(target_ids, mode_ids)):
        if "normal" not in indices:
            raise ValueError("Normal missing at an admitted physical camera")
        available_scores = {mode: None for mode in MODES if mode in indices}
        rows.append(selection_record(target, indices, "normal", available_scores))
    return rows


def select(spec, variant, plan_sha):
    from scale399_features import select_export
    from scale399_qss import decisions

    output = Path(spec["output"])
    if output.exists():
        raise RuntimeError("Control selection namespace already exists; diagnose before resuming")
    if decisions is not original_decisions:
        raise RuntimeError("Foreign selection override")
    select_export(spec, selector=partial(choose, variant))

    receipt_path = output / "complete.json"
    receipt = read(receipt_path)
    receipt["control"] = dict(variant=variant, selection_seed=VARIANTS[variant], generation_seed=43,
                              native_compatibility_method="Random_Frame", plan_sha256=plan_sha,
                              target_GT_used=False, pixels_modified=False)
    for record in receipt["records"]:
        selection = read(checked(record))
        if selection["GT_used"] is not False or selection["original_pixels_exact"] is not True:
            raise ValueError("Selection admission failed")
        if variant == "FixedPool_Normal" and any(row["mode"] != "normal" for row in selection["decisions"]):
            raise ValueError("Non-Normal selection")
    atomic_json(receipt_path, receipt)
    return pointer(receipt_path)
