# 数据、模型与来源

本发布不打包数据集、权重、完整视频或环境。下载后记录官方版本与本地 hash，并遵守各来源的许可。链接于 2026-10-27 检查；下载可用性和授权要求由上游维护。

## 上游实现与模型

| 资源 | 来源 | 本次记录 |
|:--|:--|:--|
| GSFixer 实现 | [GVCLab/GSFixer](https://github.com/GVCLab/GSFixer) | commit `19e0216934b60cb167a3ddb3c16ba1b95fe68ff4`，另有下述两项项目适配 |
| GSFixer 权重 | [flow666/GSFixer](https://huggingface.co/flow666/GSFixer) | revision `253dc3b6d83a6dcce03d6033c37ea02b83b6af27` |
| CogVideoX-5b-I2V | [zai-org](https://huggingface.co/zai-org/CogVideoX-5b-I2V) | `a6f0f4858a8395e7429d82493864ce92bf73af11` |
| DINOv2 registers large | [facebook](https://huggingface.co/facebook/dinov2-with-registers-large) | `e4c89a4e05589de9b3e188688a303d0f3c04d0f3` |
| BLIP2 OPT 2.7b | [Salesforce](https://huggingface.co/Salesforce/blip2-opt-2.7b) | `59a1ef6c1e5117b3f65523d1c6066825bcf315e3` |
| VGGT | [facebookresearch/vggt](https://github.com/facebookresearch/vggt) | 原模型 hash 见 `pretrained_assets.json` |
| 3D Gaussian Splatting | [graphdeco-inria](https://github.com/graphdeco-inria/gaussian-splatting) | commit `54c035f7834b564019656c3e3fcc3646292f727d` |
| LPIPS-VGG v0.1 | [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | `lpips==0.1.4, net='vgg', version='0.1'`，含 learned head |

模型逐文件大小和已记录 hash 位于 [pretrained_assets.json](../configs/pretrained_assets.json)。曾复用约 46.06 GB 模型文件；这不是新下载总量要求，具体按 GSFixer 需要的组件选择。VGG16 主干为 torchvision `vgg16-397923af.pth`；LPIPS-VGG 不是只算 VGG feature L1。

示例下载（在用户自己的数据盘执行；不要写入 Git）：

```bash
huggingface-cli download flow666/GSFixer \
  --revision 253dc3b6d83a6dcce03d6033c37ea02b83b6af27 \
  --local-dir /data/consistencygs/weights/GSFixer
huggingface-cli download zai-org/CogVideoX-5b-I2V \
  --revision a6f0f4858a8395e7429d82493864ce92bf73af11 \
  --local-dir /data/consistencygs/weights/CogVideoX-5b-I2V
```

G0 也使用项目早期已经批准并冻结的两个 GSFixer 修正：参考 RGB 从 `[-1,1]` 正确还原后交给参考特征网络；伪图 SSIM 使用伪图预测/目标而非真实图那一项。补丁位于 `code/scripts/gsfixer_reproduction_20261012/patches/`，冻结上游文件 hash 见 `configs/scale12_30k/planning/native_source.json`。不得再把未修正上游和项目 G0 混为同一实验。

## 数据

| 用途 | 场景 | 官方来源 |
|:--|:--|:--|
| 原四训练场景 | Re10k-1、DL3DV-2、Waymo-405841、Barn | [RealEstate10K](https://google.github.io/realestate10k/)、[DL3DV](https://github.com/DL3DV-10K/Dataset)、[Waymo](https://waymo.com/open/)、[Tanks and Temples](https://www.tanksandtemples.org/) |
| 新训练场景 | bicycle、bonsai、counter、garden、stump、flowers | [Mip-NeRF 360 官方数据](https://jonbarron.info/mipnerf360/) |
| 新训练场景 | DrJohnson、Truck | [3DGS 官方提供的 Deep Blending / Tanks & Temples 入口](https://github.com/graphdeco-inria/gaussian-splatting#training) |
| 历史开发评价 | kitchen、KITTI360 | [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)、[KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) |
| 扩规模保留评价 | treehill、Train | Mip-NeRF 360 第二部分、3DGS 的 Tanks & Temples 入口 |

`Re10k-1` 等是本项目场景别名，不是完整数据集名称。实际原文件名、相机 ID、RGB hash、K/w2c、来源和路径在 `configs/scale12/planning/assets.json` 及 `planning/pairs/` 中；不能随便下载同名文件代替。历史原四场景的抽取和配准还依赖主仓库已有 baseline 预处理记录。

所有 clean targets 来自真实 RGB。dense/publisher SfM 用于估计/配准相机和构造几何路径，不把 dense 3DGS 渲染或教师图冒充真实 GT。静态多视角的几何排序不是实际摄像机的采集时间轨迹。

## 不包含且没有公开下载地址的项目资产

- 训练所得 960-step W0/W5/G1 LoRA；本次只发布来源和已记录 hash。
- 公共 7k Gaussian/Adam 完整父状态、某些历史 VGGT/对齐产物。
- 缺陷图、条件特征、clean latent、中间 sampler/Adam 状态及完整生成视频。

这些可以在有相应原始数据时按已发布流程重新生成，但新机器上重新计算未必逐位等于历史文件。不能将路径占位符当作可下载链接，不能随意重写 hash 使缺失或不同输入通过旧实验的门禁。无对应文件时，应标记该复现阶段未就绪。
