# 初学者代码阅读版

这里是 **14 个核心文件的中文注释镜像，仅供阅读**。实际运行请在项目根目录执行 `python -m p4...`，不要运行或导入本目录下的镜像。

原训练/评估代码的**文件字节哈希**参与断点恢复和结果缓存核验。直接在原文件加注释也会改变这个哈希，使已有模型无法按原签名恢复。本次保留 `p4/` 与已冻结源码快照，独立添加 280 行普通 `#` 注释；不修改原语句、参数、字符串或 docstring。镜像位置不同会影响 `__file__` 和导入路径，因此语法一致不代表镜像可以代替原入口运行。

建议按下面顺序阅读。完整版本与验收范围见 [baseline 基础说明](../BASELINE_FOUNDATION.zh-CN.md)；所有原路径均相对于项目根目录。

| 阅读阶段 | 注释文件（对应同名原文件） | 重点理解 |
|---|---|---|
| 数据准备 | [p4/data.py](p4/data.py) | 原始编号、train/validation/test、去畸变、缩放 K、RGB/参考相机隔离 |
| 统一几何 | [p4/geometry.py](p4/geometry.py) | `w2c`/`c2w`、`-R.T @ t`、0.5 像素中心、投影、全局 Sim(3) |
| 三路初始化 | [p4/initialize.py](p4/initialize.py) | 官方模型入口、crop/resize 还原、置信度、点上限、注册覆盖率 |
| 标准 3DGS 训练 | [p4/train.py](p4/train.py) | 官方后端、L1+SSIM、增密/剪枝、快照边界、完整断点与随机状态 |
| 独立评估 | [p4/evaluate.py](p4/evaluate.py) | 仅训练相机拟合对齐、浮点 RGB 指标、逐帧证据、禁止目标曝光拟合 |
| 固定评价范围 | [p4/evaluation_protocol.py](p4/evaluation_protocol.py) | 获准且内容独立的测试/验证图及来源哈希 |
| 正式测试表 | [p4/baseline_results.py](p4/baseline_results.py) | 对已有逐帧结果重选固定名单，不重训练、不按 PNG 重算指标 |
| 验证集汇总 | [p4/validation_results.py](p4/validation_results.py) | 验证集只能使用独立 validation 协议 |
| i3dgs 输入与桥 | [p4/part2/pipeline.py](p4/part2/pipeline.py) | 原始序号稀疏采样、原生运行、输入图≠输出关键帧、Part 3 桥 |
| i3dgs 评估 | [p4/part2/evaluation.py](p4/part2/evaluation.py) | 原生层级渲染器、统一图像指标、共同有效帧 ATE 与覆盖率 |
| 闭环公共约定 | [p4/part3/__init__.py](p4/part3/__init__.py) | 训练视角插值、置信度代理、父模型来源验证 |
| 闭环训练 | [p4/part3/trainer.py](p4/part3/trainer.py) | C0/C1/C2、真实/生成监督、独立随机抽样、零权重与跨轮恢复 |
| 渲染与生成 | [p4/part3/views.py](p4/part3/views.py) | GS 相机 z 深度、GeoQuery 坐标接口、逐图生成收据 |
| 阶段依赖图 | [p4/part3/plan.py](p4/part3/plan.py) | R0→渲染→生成→融合→评估；构造计划不等于提交或完成实验 |

## 先分清几组概念

- **原图、处理图、网络输入图**：原图先完成项目去畸变/缩放；VGGT/Ω 再用各自官方预处理。每次图像几何变换都必须同步处理 K。
- **位姿、内参、点云**：位姿决定相机在世界中的朝向/位置；内参 K 决定三维射线投到哪个像素；相机和点云必须处于同一世界坐标系。
- **训练 loss 与图像质量指标**：日志末行 loss 来自当步抽到的训练图，不能称为整个训练集均值。PSNR/SSIM/LPIPS 要对所声明 split 逐图评价；LPIPS-Alex 与 VGG 必须分开命名。
- **PLY 与 checkpoint**：PLY 用于渲染；完整 checkpoint 还含优化器、增密统计、随机状态和采样队列，才能安全继续训练。相同 `iteration` 标签也要核对保存发生在 Adam 更新前还是更新后。
- **默认 online 终点与充分收敛**：i3dgs 处理完输入、控制器显示完成，不保证已达到离线充分优化的质量。关键帧数量也不代表算法总共看过多少图。
- **配置、历史计划与实际结果**：配置里列有 seed/分支不代表它真的跑过。冻结结果以 `release_v1/result_registry.json` 及各完成收据为准；通用计划里的旧调度字段不替代现行调度规则。

## 验证注释没有修改语句

从项目根目录运行（只用 Python 标准库，无需 GPU）：

```bash
python -B scripts/documentation_20261011/verify_annotated_code.py
```

脚本逐文件检查：原源码 SHA256 与冻结 release 及生成镜像时一致、AST 完全相同、去掉普通注释/非语义空行后的 token 完全相同。比较保留 docstring、常量、运算符和缩进，并用负例确认修改语句会被发现。结果写到 [annotation_verification.json](../../runs/project_documentation_20261011/annotation_verification.json)；原文件与镜像对应关系、源哈希见 [manifest.json](manifest.json)。

这只是**注释版内容等价性检查**，没有新增数值复现声明，也没有重新运行训练或评估。后续创新应在新版本与新输出目录修改实现，保留冻结原版和原模型证据。
