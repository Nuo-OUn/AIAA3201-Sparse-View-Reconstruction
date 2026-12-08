# 方法与实际源码

这里导航到实际实验实现，而非另写一套简化损失。源码仅清除机器路径/账号并统一文本编码；原始与发布 SHA256 见 `provenance/source_manifest.json`。

| 内容 | 实际实现 |
|:--|:--|
| 正常/反向/非均匀采样、scheduler target/x0、物理相机交集 | [scale/contracts.py](../code/scripts/consistency_gs_scale_20261025/contracts.py) |
| 几何路径资格检查 | [scale/path_audit.py](../code/scripts/consistency_gs_scale_20261025/path_audit.py) |
| 缺陷渲染、条件缓存、真实 GT latent | [scale/data_gpu.py](../code/scripts/consistency_gs_scale_20261025/data_gpu.py) |
| W0/W5 原始训练损失、精确 VJP、一次更新 | [scale/training.py](../code/scripts/consistency_gs_scale_20261025/training.py) |
| 42 blocks/336 投影的 LoRA 注入 | [adapters.py](../code/scripts/tracegs_reproduction_20261021/adapters.py) |
| 完整因果 VAE 的显存控制 | [memory.py](../code/scripts/teachgs_20261020/repair_v10/memory.py) |
| G1 normal+normal 科学基线 | [g1/training.py](../code/scripts/consistency_gs_g1_followup_20261026/training.py) |
| G1 两视频双卡梯度求和/主优化器 | [g1/parallel4_v1/trainer.py](../code/scripts/consistency_gs_g1_followup_20261026/parallel4_v1/trainer.py) |
| 固定终态 LoRA 推理及逐帧评价 | [scale/inference.py](../code/scripts/consistency_gs_scale_20261025/inference.py) |
| 完整 30k 与三轮伪图替换 | [reconstruction/worker.py](../code/scripts/consistency_gs_scale_reconstruction_20261026/worker.py) |
| 同起点 Adam/真实与伪相机队列 | [reconstruction/scene.py](../code/scripts/consistency_gs_scale_reconstruction_20261026/scene.py) |
| 独立固定视角评价 | [reconstruction/evaluation.py](../code/scripts/consistency_gs_scale_reconstruction_20261026/evaluation.py) |

## 训练定义

两个视频共用训练噪声时间，各自有独立噪声。按实际 scheduler 的 `prediction_type` 构造 epsilon/sample/v_prediction 目标。两项 repair MSE 各除以 2。接收一致性的一侧轮流变化，另一侧的预测在该项中停止梯度；**两侧仍都接收自己的 repair 梯度**。

一致性比较预测 x0 的解码 RGB，不比较噪声预测本身，不反转 latent。VAE 的完整时间依赖保留；接收侧计算 `d L_cons / d prediction` 后重算同一 Transformer 前向，要求预测与第一次一致，再把该 VJP 加到 repair 反向中。只有旁路的目标侧使用 `no_grad`，不能把接收侧解码器整体 `no_grad`。RGB 转换和 clamp 的实际位置见 `teachgs_20261020/train_teachgs.py::decode_rgb`。

反向同步交换首尾参考及条件特征；非均匀模式在冻结的几何排序真实照片路径上单调采样，保留端点与共同内部相机，不插值 RGB。每个基础配对固定描述；共享一次文本 dropout 决定。真实内部 GT 只进入监督/加噪目标，不作为额外干净条件。

固定配置：rank/alpha 32/32，LoRA dropout 0，骨干 BF16/LoRA FP32；AdamW lr `1e-5`、betas `(0.9,0.999)`、eps `1e-8`、weight_decay `.01`，无 warm-up、衰减或新增梯度裁剪。12 场景 × 4 配对 × 20 更新 = 960；每对增强反向/非均匀各 10 次。模型比较选择固定 960 终态，不按分数挑 checkpoint。

## 完整 3DGS

三组同场景从相同完整 7k Gaussian、Adam、相机采样状态出发。7k/17k/27k 每轮重新渲染该分支的 GS，并用对应修复器生成 7 段；替换上一轮伪监督，最后到 30k。相机路径和生成 seed 43 固定，模型间不共享后继伪图或 GS。

真实视图与伪视图采用原生 loader/RegSet，伪相机独立序列化 RNG。原生增密、剪枝、opacity reset、SH 及学习率按全局步数继续。伪监督权重 `sin((t-7000)/23000*pi)` 不在 17k/27k 归零重启；具体真实/伪损失按冻结上游 `train.py` 与已使用的伪图 SSIM 修正执行。每例新增 22999 次 optimizer.step 调用；原生第 30000 次只反传不 step，不能把终态标签等同于新增 23000 次参数更新。

## 复用工程的边界

`code/scripts/` 保留原模块路径，部分较早名称是工具依赖。它们不代表启用 TeachGS、TRACE-GS 蒸馏、联合去噪或额外教师。调度控制器中保留的历史工作流仅为源码依赖记录，公开复现使用文档指定的科学入口；不要运行旧 launch/controller 连接旧集群。G1 取消的 reconstruction 子包没有收入本发布。
