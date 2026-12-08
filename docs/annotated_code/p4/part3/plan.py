# 初学者注释镜像｜原始文件：p4/part3/plan.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 通用阶段图构造器：描述 R0 → 渲染 → 生成 → 训练 → 评估的依赖，只构造计划，不执行作业。

"""Reviewable stage DAG only: building a plan never submits or evaluates anything."""
from pathlib import Path

from p4.part3 import config


def artifact(path, field=None, value=None):
    return {"path": path, **({"field": field, "value": value} if field else {})}


# 这是通用/历史规划入口；冻结 C1/C2 配对修复的真实产物应查 release_v1 和 selective_rerun 收据。
# 不要用这个通用计划直接覆盖已冻结结果，后续创新需要独立版本和输出目录。
def build_stages(cfg=None, scenes=None, seeds=None, branches=None, config_path="configs/part3.json", full_grid=False):
    """Return controller-compatible stages with explicit environment/asset gates.

    Part 2 bridge paths are intentionally stable and shared across downstream
    GS/generation seeds. Root orchestration attaches Part 2 dependency names;
    file requirements already enforce that only complete sparse bridges run.
    Defaults restrict C3/C5 to predeclared ablation scenes and extra scenes to
    their smaller seed list. full_grid=True exposes every configured branch
    and seed on each selected scene. Explicit seeds override the default list.
    """
    cfg = cfg or config(config_path)
    stages = []
    explicit_seeds = seeds is not None
    # seeds/branches 是计划配置，不是完成实验的证明；多 seed 均值必须从真实完成的同协议结果统计。
    scenes, seeds, branches = scenes or cfg["scenes"], seeds or cfg["seeds"], branches or cfg["branches"]
    supported = {"C0", "C1", "C2", "C3", "C5"}
    if not set(branches) <= supported:
        raise ValueError("C4 is a documented optional research extension, not an executable prepared branch")
    gs_env = artifact("logs/environment_ready.json")
    gen_env = artifact("logs/part3_environment_ready.json", "status", "cpu_imports_ready")
    assets = artifact("weights/geoquery/verified.json", "status", "verified")
    metrics = artifact("logs/metric_assets_ready.json")

    # add 只收集 command、输入条件、依赖及输出完成标志。此文件没有调用 sbatch。
    # 计划里的历史调度字段不替代现行 A40 debug、额度与安全恢复要求。
    def add(name, command, outputs, requires=(), depends=(), action="gs", cpu=False):
        if len(name) > 48:
            raise ValueError("Stage identifier exceeds scheduler limit")
        stages.append({"name": name, "command": command, "outputs": outputs, "requires": list(requires),
                       "depends": list(depends), "time": cfg["gpu_time"], "cpus": 4, "mem": "48G",
                       "cpu_only": cpu, "formal": cfg["formal"], "prefer_debug": bool(cfg["training_diagnostic"] and not cpu),
                       "max_attempts": cfg["max_attempts"], "retry_statuses": ["COMPLETED", "TIMEOUT", "PREEMPTED", "NODE_FAIL"],
                       "suite": "part3", "action": action})

    # 每个场景复用 Part 2 的 sparse 桥；不同 GS/生成 seed 不意味着重新估计了一遍 i3dgs 相机。
    for scene in scenes:
        dataset = f"runs/part2/{scene}/sparse/dataset"
        bridge = artifact(f"runs/part2/{scene}/sparse/part2_complete.json", "status", "complete")
        diagnostic = cfg["training_diagnostic"]
        scene_seeds = (cfg.get("extra_scene_seeds", [cfg["seeds"][0]])
                       if not (full_grid or diagnostic or explicit_seeds) and scene in cfg.get("extra_scenes", []) else seeds)
        scene_branches = [branch for branch in branches
                          if full_grid or diagnostic or branch not in ("C3", "C5")
                          or scene in cfg["ablation_scenes"]]
        for seed in scene_seeds:
            stem = f"{scene.lower().replace('-', '')}_{seed}"
            if diagnostic:
                stem = "smoke_" + stem
            base = f"runs/{'diagnostic/part3' if diagnostic else 'part3'}/{scene}/seed{seed}"
            # 所有分支先从同一个 R0 checkpoint 出发；R0 本身先做真实图训练并保存完成收据。
            r0 = f"{base}/R0"
            origin = f"{r0}/checkpoints/latest.pth"
            common = ["--config", str(config_path), "--seed", str(seed), "--max-seconds", str(cfg["max_seconds"])]
            r0_stage = f"p3_{stem}_r0"
            add(r0_stage, ["bash", "scripts/part3_python.sh", "r0", "--dataset", dataset, "--output", r0, *common],
                [artifact(f"{r0}/training_status.json", "status", "complete")],
                [gs_env, bridge] + ([artifact(cfg["smoke_gate"], "status", "complete")] if cfg.get("smoke_gate") else []))

            # 评价作为独立阶段执行；通用阶段输出仍需经过正式内容去重汇总入口才能进入发表表格。
            def evaluation(name, folder, iteration, dependency):
                split = cfg["evaluation_split"]
                add(name, ["bash", "scripts/run_python.sh", "-m", "p4.evaluate", "--prepared", f"data/prepared/{scene}",
                           "--dataset", dataset, "--model", folder, "--iteration", str(iteration), "--split", split],
                    [artifact(f"{folder}/evaluation/{split}/iteration_{iteration}/summary.json", "status", "complete")],
                    [gs_env, metrics], [dependency], "independent_evaluation")

            evaluation(f"p3_{stem}_r0_eval", r0, cfg["r0_iterations"], r0_stage)
            for branch in scene_branches:
                previous_folder, previous_stage = r0, r0_stage
                # 两轮都依次等待上一轮训练完成，才能确定新的父模型；完整闭环允许第二轮生成因分支而不同。
                for round_number in (1, 2):
                    prefix = f"p3_{stem}_{branch.lower()}r{round_number}"
                    folder = f"{base}/{branch}/R{round_number}"
                    parent = f"{previous_folder}/checkpoints/latest.pth"
                    round_args = ["--branch", branch, "--round", str(round_number), *common]
                    deps = [previous_stage]
                    generated = None
                    # C0 没有生成阶段；其他分支先从父模型渲染，再生成，再融合，不能跳过来源链。
                    if branch != "C0":
                        generated = f"{folder}/generation"
                        rendered = f"{folder}/rendering"
                        generation_parent = origin if branch == "C3" else parent
                        add(prefix + "_render", ["bash", "scripts/part3_python.sh", "render", "--dataset", dataset,
                            "--parent", generation_parent, "--output", rendered, *round_args],
                            [artifact(f"{rendered}/rendered.json", "status", "complete")], [gs_env], deps, "render")
                        generator_command = "generate"
                        add(prefix + "_gen", ["bash", "scripts/part3_python.sh", generator_command,
                            "--rendered", rendered, "--output", generated, *round_args],
                            [artifact(f"{generated}/generated.json", "status", "complete")],
                            [gen_env, assets] if branch != "C5" else [gen_env], [prefix + "_render"], "generate", cpu=branch == "C5")
                        deps = [prefix + "_gen"]
                    command = ["bash", "scripts/part3_python.sh", "train", "--dataset", dataset,
                               "--parent", parent, "--origin", origin, "--output", folder, *round_args]
                    if generated:
                        command += ["--generated", generated]
                    add(prefix + "_fit", command, [artifact(f"{folder}/training_status.json", "status", "complete")],
                        [gs_env], deps)
                    evaluation(prefix + "_eval", folder, cfg["r0_iterations"] + round_number * cfg["round_iterations"], prefix + "_fit")
                    previous_folder, previous_stage = folder, prefix + "_fit"
    return stages
