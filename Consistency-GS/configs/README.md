# 配置口径

这些是实际实验的科学配置与固定采样表，机器路径替换为 `${PROJECT_ROOT}` / `${ARTIFACT_ROOT}` 等占位符。没有发布可直接连接旧集群的任务清单、账户凭据或运行中的控制器状态。

- `scale12/`：W0/W5 各两个 seed、960 更新；包含 52 个基础路径计划（48 训练 + 4 评价）、相机与 RGB 来源哈希、两份原样采样/噪声顺序。
- `g1_repair/`：同初始化与采样，训练时忽略增强列而使用 normal+normal。**effective_scope.json 覆盖原始 protocol 中后来取消的重建范围**。
- `scale12_30k/`：20 条 G0/W0/W5 的同父模型完整三轮重建，固定 train/validation/test、三轮轨迹、adapter 来源、native 参数和源码指纹。
- `weights_*`、`perceptual`、`early_30k`：旧 320 步独立实验的配置；不混用当前 960 权重、LPIPS-VGG 或两训练 seed。
- `pretrained_assets.json`：公开基础权重的原文件版本、大小与已有 hash。
- `evaluated_adapters.json`：已评价的 G0/W0/W5 模型来源和终态 hash；G1 来源见 `g1_endpoints.json`。
- `workspace_file_map.json`：归档配置到独立工作区的对应关系，供 CPU 导出工具使用。

相机配置包含几何矩阵和文件标识，不包含 RGB 像素数据。历史 JSON 中的 `PENDING` 字段可能是**冻结的规划时状态**，不替代 `provenance/completion.json` 中最终完成范围。原 JSON 指针 hash 记录的是原文件内容；重定位后不应假称字节完全相同。
