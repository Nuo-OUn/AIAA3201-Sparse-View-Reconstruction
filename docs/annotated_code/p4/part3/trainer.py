# 初学者注释镜像｜原始文件：p4/part3/trainer.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 闭环训练：始终保留真实图监督，按预定频率加入生成图，并恢复模型、Adam、采样队列与随机状态。

"""Standard 3DGS continuation with separate real and confidence-weighted pseudo loss.

All branches share the exact R0 checkpoint, fixed estimated cameras, native
Gaussian representation/optimizer/density control and total step schedule.
Each iteration performs one optimizer update; real RGB is supervised every
iteration. A pseudo term is added every configured N steps. No depth loss,
exposure fitting, pose optimization or test/reference data access occurs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import signal
import time

import numpy as np
from PIL import Image

from p4.common import atomic_json, load_json, sha256
from p4.part3 import (check_files, checkpoint_info, digest, immutable_inputs,
                     validate_round_parent, validate_sparse)
from p4.train import (_atomic_ply, _atomic_torch_save, _prepare_native_point_cache,
                      _reference_options, _restore_gaussian_parameters,
                      build_render_camera, capture_rng, default_pipeline,
                      full_k_camera_adapter, load_backend, next_camera_index, restore_rng)


# 每个生成像素有权重，L1 按权重质量归一化；全零权重时返回 None，避免除以 0。
# 权重全为 1 时退化为等权版本，是 C2 与 C1 对照关系的必要检查。
def weighted_loss(torch, losses, prediction, target, weights, dssim):
    """Official SSIM window, with spatial weighting and a safe zero-weight skip."""
    import torch.nn.functional as functional
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Nonfinite or negative generated confidence")
    total = weights.sum()
    if total.item() <= 0:
        return None
    l1 = ((prediction - target).abs().mean(0) * weights).sum() / total
    # Pinned loss_utils.ssim returns a scalar, so retain its exact local
    # Gaussian-window formula before reducing by valid confidence mass.
    window = losses.create_window(11, 3).to(device=prediction.device, dtype=prediction.dtype)
    first, second = prediction[None], target[None]
    mu1 = functional.conv2d(first, window, padding=5, groups=3)
    mu2 = functional.conv2d(second, window, padding=5, groups=3)
    var1 = functional.conv2d(first * first, window, padding=5, groups=3) - mu1.square()
    var2 = functional.conv2d(second * second, window, padding=5, groups=3) - mu2.square()
    cov = functional.conv2d(first * second, window, padding=5, groups=3) - mu1 * mu2
    structural = ((2 * mu1 * mu2 + .01 ** 2) * (2 * cov + .03 ** 2) /
                  ((mu1.square() + mu2.square() + .01 ** 2) * (var1 + var2 + .03 ** 2)))
    # SSIM 用 11×11 邻域；只信任中心像素还不够。先腐蚀权重，防止不可信邻域参与结构损失。
    # 若没有完整可信窗口，但仍有有效像素，则只使用有效 L1。
    # SSIM is only used when the whole 11x11 support is trusted; otherwise its
    # window would leak rejected generated pixels into accepted supervision.
    eroded = -functional.max_pool2d(-weights[None, None], 11, stride=1, padding=5)[0, 0]
    structural_mass = eroded.sum()
    if structural_mass.item() <= 0:
        return l1
    ssim_loss = ((1 - structural[0].mean(0)) * eroded).sum() / structural_mass
    return (1 - dssim) * l1 + dssim * ssim_loss


# 生成数据必须与分支、轮次、配置、种子、稀疏输入和父模型一致；逐文件哈希防止错用其他轮生成图。
def read_pseudo(args, cfg, parent_sha, fingerprint):
    if args.round == 0 or args.branch == "C0":
        if args.generated:
            raise ValueError("Real-only stages cannot use generated observations")
        return [], None
    if not args.generated:
        raise ValueError("Generated branch requires this round's generation receipt")
    folder = Path(args.generated)
    manifest = load_json(folder / "generated.json")
    inputs = manifest["inputs"]
    if (manifest.get("status") != "complete" or inputs["dataset_fingerprint"] != fingerprint
            or inputs["round"] != args.round or inputs["branch"] != args.branch
            or inputs["seed"] != args.seed or inputs["generation_seed"] != args.seed
            or inputs["config_hash"] != digest(cfg)):
        raise ValueError("Generated provenance differs from this sparse-data stage")
    validate_round_parent(args.round, args.branch, inputs["parent_iteration"], cfg)
    expected_parent = parent_sha
    if args.branch == "C3" and args.round == 2:
        if not args.origin:
            raise ValueError("C3 round two must explicitly identify the shared R0 checkpoint")
        origin = checkpoint_info(args.origin)
        if origin["iteration"] != cfg["r0_iterations"] or origin["dataset_fingerprint"] != fingerprint:
            raise ValueError("C3 origin is not this run's R0")
        expected_parent = sha256(args.origin)
    if inputs["parent_checkpoint_sha256"] != expected_parent:
        raise ValueError("Generated views were not derived from the declared scene parent")
    check_files(folder, manifest["files"])
    accepted = []
    for view in manifest["views"]:
        if view["parent_checkpoint_sha256"] != expected_parent:
            raise ValueError("Per-view generation parent differs from the round")
        weights = np.load(folder / view["weights"], allow_pickle=False)
        if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
            raise ValueError("Generated weights must be finite and within [0,1]")
        if view["accepted"] and np.any(weights > 0):
            rgb = np.asarray(Image.open(folder / view["rgb"]).convert("RGB"), dtype=np.float32) / 255
            if rgb.shape != (view["height"], view["width"], 3) or weights.shape != rgb.shape[:2]:
                raise ValueError("Generated RGB/weight/camera dimensions differ")
            accepted.append({**view, "pixels": rgb, "weight_pixels": weights})
    return accepted, sha256(folder / "generated.json")


# 生成视图使用单独队列和 RNG；这样开启生成监督不会消耗真实相机的随机数，保证配对可比。
def _pseudo_index(queue, count, rng):
    if not queue:
        queue.extend(range(count))
    return queue.pop(rng.randint(0, len(queue) - 1))


# R0 从稀疏桥初始化；后续轮接续父 checkpoint，预算由累计 iteration 明确给定。
# C0 只训真实图，C1 用等权生成监督，C2 用置信度加权生成监督；是否提升是研究结果，不是代码通过条件。
def train_stage(args, cfg):
    started = time.perf_counter()
    output, dataset_path = Path(args.output), Path(args.dataset)
    model, fingerprint, manifest = validate_sparse(dataset_path)
    if manifest.get("diagnostic") and not cfg["training_diagnostic"]:
        raise ValueError("A diagnostic Part 2 bridge cannot become formal Part 3 evidence")
    if args.round not in (0, 1, 2) or (args.round == 0) != (args.branch == "R0"):
        raise ValueError("R0 uses round zero; branches use rounds one and two")
    total = cfg["r0_iterations"] + cfg["rounds"] * cfg["round_iterations"]
    initial = 0 if args.round == 0 else cfg["r0_iterations"] + (args.round - 1) * cfg["round_iterations"]
    final = cfg["r0_iterations"] + args.round * cfg["round_iterations"]
    parent_sha = None
    # 跨轮接续必须恰好位于预定边界，并来自同一数据指纹；不能把别的场景/轮次最佳测试模型塞进来。
    if args.round:
        if not args.parent:
            raise ValueError("A continuation stage needs the immediately preceding complete checkpoint")
        parent = checkpoint_info(args.parent)
        if parent["iteration"] != initial or parent["dataset_fingerprint"] != fingerprint:
            raise ValueError("Training parent is not this sparse run's preceding round")
        parent_sha = sha256(args.parent)
    pseudo, pseudo_hash = read_pseudo(args, cfg, parent_sha, fingerprint)
    inputs = {"dataset_fingerprint": fingerprint, "config_hash": digest(cfg), "seed": args.seed,
              "branch": args.branch, "round": args.round, "initial_iteration": initial, "final_iteration": final,
              "parent_checkpoint_sha256": parent_sha, "generated_manifest_sha256": pseudo_hash,
              "implementation_sha256": {name: sha256(Path(__file__).parent / name) for name in ("__init__.py", "trainer.py", "views.py")},
              "sampling_protocol": "independent_pseudo_rng_v1",
              "pseudo_rng_round_policy": "reset_each_new_round_seed_plus_1000003_plus_round; restore_same_stage",
              "legacy_parent_adoption_authorized": bool(getattr(args, "allow_legacy_parent", False))}
    inputs["backend_adapter_sha256"] = {name: sha256(Path(__file__).parents[1] / name) for name in ("train.py", "geometry.py")}
    immutable_inputs(output, inputs)
    latest = output / "checkpoints/latest.pth"
    if (output / "training_status.json").exists():
        status = load_json(output / "training_status.json")
        if status.get("status") == "complete":
            checkpoint_info(latest)
            return status
    backend = load_backend()
    torch = backend.torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    options = argparse.Namespace(dataset=dataset_path.resolve(), output=output.resolve(),
                                 iterations=total, white_background=False)
    dataset, optimization = _reference_options(backend, options)
    # 训练协议记录 loss、监督频率、权重、后端版本和源码哈希；“都是 13k”并不代表监督量完全一样。
    protocol = {**inputs, "optimizer": vars(optimization), "vendor_commit": backend.commit,
                "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                "dataset_manifest_sha256": sha256(dataset_path / "manifest.json"),
                "source_manifest_sha256": manifest["source_manifest_sha256"],
                "real_supervision": "every_step", "loss": "native_real_L1_SSIM_plus_weight_normalized_pseudo_L1_SSIM",
                "pseudo_lambda": cfg["pseudo_lambda"], "pseudo_every": cfg["pseudo_every"],
                "old_pseudo_policy": "replace_each_round", "real_cameras_fixed": True,
                "exposure": False, "depth_supervision": False, "antialiasing": False, "white_background": False,
                "training_kind": "part3_standard_3dgs", "diagnostic": cfg["training_diagnostic"],
                "snapshot_boundary": "after_optimizer; one_update_per_iteration"}
    protocol_hash = digest(protocol)
    protocol["protocol_hash"] = protocol_hash
    atomic_json(output / "training_protocol.json", protocol)
    atomic_json(output / "run_config.json", protocol)
    gaussians = backend.GaussianModel(dataset.sh_degree, optimization.optimizer_type)
    _prepare_native_point_cache(model, dataset_path)
    with full_k_camera_adapter(backend, model):
        scene = backend.Scene(dataset, gaussians, shuffle=False)
    cameras = sorted(scene.getTrainCameras(), key=lambda cam: cam.image_name)
    if scene.getTestCameras() or len(cameras) != len(model.images):
        raise ValueError("Train-only sparse camera invariant failed")
    if not np.isfinite(scene.cameras_extent) or scene.cameras_extent <= 0:
        raise ValueError("Degenerate sparse camera extent")
    gaussians.training_setup(optimization)
    gaussians._exposure.requires_grad_(False)
    order = [camera.image_name for camera in cameras]
    # 真实采样队列沿父状态延续；生成 RNG 每个新轮按预定种子重置，同一轮 debug 恢复则还原其当前状态。
    remaining, pseudo_remaining = [], []
    pseudo_rng = random.Random(args.seed + 1000003 + args.round)
    iteration = initial
    timing = {"training_seconds": 0., "prior_process_seconds": 0., "jobs": 1, "pseudo_updates": 0}
    trace = []
    restore_path = latest if latest.is_file() else (Path(args.parent) if args.parent else None)
    # 恢复完整高斯/Adam、真实队列与随机状态；同轮恢复还恢复生成队列、其独立 RNG、trace 和计时。
    # 旧 R0 的明确授权迁移与同阶段无条件恢复是不同操作，代码分别检查。
    if restore_path:
        state = torch.load(restore_path, map_location="cpu", weights_only=False)
        if state.get("part3_checkpoint_version") != 1 or state["camera_order"] != order:
            raise ValueError("Invalid or incompatible Part 3 recovery state")
        if state["config_hash"] != digest(cfg) or state["dataset_fingerprint"] != fingerprint or state["seed"] != args.seed:
            raise ValueError("Continuation changed the seed, fixed protocol, or sparse dataset")
        if restore_path == latest and state["protocol_hash"] != protocol_hash:
            raise ValueError("Debug resume changed its stage protocol")
        if state.get("sampling_protocol") != "independent_pseudo_rng_v1":
            if restore_path == latest or not getattr(args, "allow_legacy_parent", False):
                raise ValueError("Legacy checkpoint requires explicit allow_legacy_parent adoption into a NEW candidate stage; same-stage legacy resume forbidden")
        iteration = int(state["iteration"])
        if not initial <= iteration <= final or (restore_path != latest and iteration != initial):
            raise ValueError("Checkpoint iteration is outside this stage")
        captured = _restore_gaussian_parameters(torch, state["gaussians"])
        gaussians.restore(captured, optimization)
        gaussians._exposure.requires_grad_(False)
        remaining = list(state["remaining_camera_indices"])
        if len(set(remaining)) != len(remaining) or any(not isinstance(i, int) or not 0 <= i < len(cameras) for i in remaining):
            raise ValueError("Invalid real camera sampling recovery queue")
        if restore_path == latest:
            if state.get("sampling_protocol") != "independent_pseudo_rng_v1" or "pseudo_rng_state" not in state:
                raise ValueError("Candidate resume requires saved independent pseudo RNG state")
            pseudo_rng.setstate(state["pseudo_rng_state"])
            pseudo_remaining = list(state["remaining_pseudo_indices"])
            if len(set(pseudo_remaining)) != len(pseudo_remaining) or any(not isinstance(i, int) or not 0 <= i < len(pseudo) for i in pseudo_remaining):
                raise ValueError("Invalid pseudo camera sampling recovery queue")
            trace, timing = state["trace"], state["timing"]
            timing["jobs"] += 1
        restore_rng(torch, state["rng"])
        del state, captured
    pipe, background = default_pipeline(), torch.zeros(3, device="cuda")
    stop = {"reason": None}
    old_handlers = {}
    for name in ("SIGINT", "SIGTERM", "SIGUSR1"):
        sig = getattr(signal, name, None)
        if sig is not None:
            old_handlers[sig] = signal.signal(sig, lambda signal_number, _frame: stop.update(reason=signal.Signals(signal_number).name))
    previous_seconds = timing["prior_process_seconds"]

    # 完整 checkpoint 用于下一段或下一轮；保存 reason 可区分定期快照、完成或安全暂停。
    def save(reason):
        torch.cuda.synchronize()
        saved_timing = {**timing, "prior_process_seconds": previous_seconds + time.perf_counter() - started}
        state = {"part3_checkpoint_version": 1, "protocol_hash": protocol_hash, "config_hash": digest(cfg),
                 "dataset_fingerprint": fingerprint, "seed": args.seed, "iteration": iteration,
                 "gaussians": gaussians.capture(), "camera_order": order,
                 "remaining_camera_indices": list(remaining), "remaining_pseudo_indices": list(pseudo_remaining),
                 "rng": capture_rng(torch), "sampling_protocol": "independent_pseudo_rng_v1",
                 "pseudo_rng_state": pseudo_rng.getstate(), "timing": saved_timing, "trace": trace, "reason": reason}
        _atomic_torch_save(torch, state, latest)
        atomic_json(output / "training_trace.json", trace)

    try:
        for step in range(iteration + 1, final + 1):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            gaussians.update_learning_rate(step)
            if step % 1000 == 0:
                gaussians.oneupSHdegree()
            # 每个优化步先有一个真实图 loss，生成图只有在 pseudo_every 命中时额外加入。
            real = cameras[next_camera_index(remaining, len(cameras))]
            package = backend.render(real, gaussians, pipe, background, use_trained_exp=False)
            prediction, target = package["render"], real.original_image.to("cuda")
            l1 = backend.losses.l1_loss(prediction, target)
            structural = backend.losses.ssim(prediction, target)
            # real_loss 是当前真实图的 L1+SSIM 混合；pseudo_loss 在日志中是未乘 pseudo_lambda 的生成项。
            # 总反向 loss = real_loss + pseudo_lambda × pseudo_loss（当生成项有效时），不可直接把日志两项当相同口径。
            real_loss = (1 - optimization.lambda_dssim) * l1 + optimization.lambda_dssim * (1 - structural)
            loss = real_loss
            pseudo_value = None
            # Densification statistics are collected from real support only,
            # preventing a generated hallucination from controlling topology.
            # 生成图的梯度可以更新高斯，但增密统计只看真实图；避免幻觉直接决定拓扑增生。
            if pseudo and step % cfg["pseudo_every"] == 0:
                chosen = pseudo[_pseudo_index(pseudo_remaining, len(pseudo), pseudo_rng)]
                camera = build_render_camera(chosen["w2c"], chosen["K"], chosen["width"], chosen["height"], torch)
                generated_package = backend.render(camera, gaussians, pipe, background, use_trained_exp=False)
                generated_target = torch.as_tensor(chosen["pixels"], device="cuda").permute(2, 0, 1)
                weights = torch.as_tensor(chosen["weight_pixels"], device="cuda")
                term = weighted_loss(torch, backend.losses, generated_package["render"], generated_target,
                                     weights, optimization.lambda_dssim)
                # 无有效生成权重时，只跳过额外项；真实图 loss 仍 backward，不能让整步真实监督消失。
                if term is not None:
                    loss = loss + cfg["pseudo_lambda"] * term
                    pseudo_value = float(term.detach().item())
                    timing["pseudo_updates"] += 1
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite Part 3 fitting loss")
            loss.backward()
            with torch.no_grad():
                if step < optimization.densify_until_iter:
                    visible, radii = package["visibility_filter"], package["radii"]
                    gaussians.max_radii2D[visible] = torch.maximum(gaussians.max_radii2D[visible], radii[visible])
                    gaussians.add_densification_stats(package["viewspace_points"], visible)
                    if step > optimization.densify_from_iter and step % optimization.densification_interval == 0:
                        gaussians.densify_and_prune(optimization.densify_grad_threshold, .005, scene.cameras_extent,
                                                 20 if step > optimization.opacity_reset_interval else None, radii)
                    if step % optimization.opacity_reset_interval == 0:
                        gaussians.reset_opacity()
                # Part 3 每步调用一次 Adam，并在更新后导出轮末 PLY；边界区别于锁定官方 Part 1 的快照语义。
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
            if pseudo and step % cfg["pseudo_every"] == 0:
                del generated_package, generated_target, weights, term
            torch.cuda.synchronize()
            timing["training_seconds"] += time.perf_counter() - tick
            iteration = step
            # 日志只采样部分迭代。曲线应标出真实记录步数，末行是该步训练样本 loss，而非全训练集评价。
            if step % 100 == 0 or step in (initial + 1, final):
                row = {"iteration": step, "real_loss": float(real_loss.detach().item()), "pseudo_loss": pseudo_value,
                       "gaussians": int(gaussians.get_xyz.shape[0]), "training_seconds": timing["training_seconds"]}
                trace.append(row)
                print(row, flush=True)
            if time.perf_counter() - started >= args.max_seconds:
                stop["reason"] = stop["reason"] or "max_seconds"
            if step % cfg["checkpoint_every"] == 0 or step == final or stop["reason"]:
                save("complete" if step == final else stop["reason"] or "periodic")
            if stop["reason"]:
                break
        # 只有达到本轮目标迭代才输出 complete；暂停保留安全断点，异常保留上一完整状态与失败原因。
        completed = iteration == final
        if completed:
            folder = output / "point_cloud" / f"iteration_{final}"
            _atomic_ply(gaussians, folder / "point_cloud.ply")
            atomic_json(folder / "metadata.json", {"iteration": final, "ply_sha256": sha256(folder / "point_cloud.ply"),
                        "active_sh_degree": int(gaussians.active_sh_degree), "protocol_hash": protocol_hash,
                        "training_seconds": timing["training_seconds"], "snapshot_boundary": "after_optimizer",
                        "diagnostic": cfg["training_diagnostic"]})
            # A resumed final-step checkpoint can finish an interrupted PLY export.
            if not latest.exists():
                save("complete")
        status = {"status": "complete" if completed else "paused_at_safe_boundary", "iteration": iteration,
                  "target_iterations": final, "stage_initial_iteration": initial, "optimizer_updates": iteration - initial,
                  "checkpoint_sha256": sha256(latest), "checkpoint": str(latest.resolve()),
                  "dataset_fingerprint": fingerprint, "protocol_hash": protocol_hash,
                  "accepted_pseudo_views": len(pseudo), "all_generated_rejected": bool(args.generated and not pseudo),
                  "training_seconds": timing["training_seconds"], "cumulative_process_seconds": previous_seconds + time.perf_counter() - started,
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "reason": "complete" if completed else stop["reason"]}
        atomic_json(output / "training_status.json", status)
        return status
    except Exception as error:
        atomic_json(output / "training_status.json", {"status": "failed", "last_complete_iteration": iteration,
                    "error": str(error), "recover_from": str(latest) if latest.exists() else None})
        raise
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
