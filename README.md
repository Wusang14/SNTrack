# snn1 脉冲版 OSTrack 说明书

**版本概述**
- 独立的 SNN 版 OSTrack 项目，目录位于 `snn1/`，与主工程共用数据与评测工具。
- 支持 SNN/ANN 两种前向模式：训练期启用脉冲神经元，推理期可根据配置切换。

**目录结构**
- `models/` 脉冲版主干与头部、追踪器封装
- `train/` 训练入口、训练器、示例 STDP 学习规则与数据加载
- `eval/` 验证集运行与指标统计（AO/Success/Precision）
- `tools/` GOT-10k 本地评估与官方提交打包工具
- `utils/` 通用工具与依赖说明

**安装依赖**
- 创建环境并安装：
  - `conda create -n ostrack_snn1 python=3.10 -y`
  - `conda activate ostrack_snn1`
  - `pip install -r snn1/utils/requirements.txt`

**数据与路径设置**
- 验证集与主评测使用主工程路径配置：在 `lib/test/evaluation/local.py` 设置 `got10k_path`、`results_path` 等（文件自动生成，首次运行会报错提示路径未配置）。参考 `lib/test/evaluation/environment.py:113`。
- 本地脚本使用 `snn1/utils/env.py` 约定数据与输出目录：`snn1/utils/env.py:7-10`。

## 项目介绍

**1. SNN 实现方式**
- 基于 ViT 的脉冲化改造：在注意力与 MLP 中引入脉冲神经元节点 PLIF，支持时间步迭代。
- 脉冲神经元 PLIF（参数化泄漏积分与发放阈值），含代理梯度：`snn1/models/ostrack_snn/vit_snn.py:15-35`。
- 脉冲注意力与 MLP：在 `use_neuron=True` 时对 `q/k/v`、全连接输出进行脉冲化；在 `use_neuron=False` 时走 ANN 兼容路径：`snn1/models/ostrack_snn/vit_snn.py:54-89, 92-116`。
- 时间步迭代：每个 Block 内循环 `time_steps` 次，模拟离散时间的膜电位演化：`snn1/models/ostrack_snn/vit_snn.py:130-137`。
- 位置编码与模板/搜索拼接：沿用 OSTrack 的模板/搜索双位置编码与 Token 拼接方案：`snn1/models/base_backbone.py:30-78, 79-101`。

**2. 层级架构**
- Backbone：`VisionTransformerSNN`（PatchEmbed → 若干 `BlockSNN` → LayerNorm）`snn1/models/ostrack_snn/vit_snn.py:140-168`；继承 `BaseBackbone` 管理模板/搜索位置编码与 Token 组织 `snn1/models/base_backbone.py:13-29`。
- BlockSNN：`SpikingAttention` + `SpikingMlp`，可选 DropPath，支持 `time_steps` 循环 `snn1/models/ostrack_snn/vit_snn.py:118-137`。
- Head：`CenterPredictor`，从搜索特征图预测中心、偏移与尺寸，输出 `pred_boxes` `snn1/models/head.py:15-36, 49-72, 75-80`。
- Model：`OSTrackSNN` 将 Backbone 与 Head 组装，负责前向融合与输出字典 `snn1/models/ostrack_snn/ostrack_snn.py:9-26, 28-41`。
- Tracker：`TrackerSNN` 封装初始化与逐帧跟踪，并适配 ANN 权重命名到 SNN 模块 `snn1/models/tracker_snn.py:12-31, 42-63`。

**3. 前向与反向传播**
- 前向（跟踪）：
  - 模板/搜索图像经 PatchEmbed，叠加各自位置编码；按 `CAT_MODE` 合并 Token：`snn1/models/base_backbone.py:79-101`。
  - 通过若干 `BlockSNN`，在每个 Block 内循环 `time_steps` 进行脉冲化注意力与 MLP：`snn1/models/ostrack_snn/vit_snn.py:130-137`。
  - 还原模板/搜索 Token，送入中心头生成分数图与框：`snn1/models/ostrack_snn/ostrack_snn.py:28-41`。
- 反向（训练）：
  - 代理梯度：PLIFNode 采用 STE 近似，将离散发放的不可导性替换为 Sigmoid 近似并做梯度替换：`snn1/models/ostrack_snn/vit_snn.py:31-35`。
  - 标准反传：训练入口沿用主工程 `LTRTrainer` 与 `OSTrackActor`，计算 `giou/l1/focal/cls` 损失并反传：`snn1/train/train_script_snn.py:54-63`。
  - 可选 STDP：示例 `SNNActor` 展示如何在每步更新中对 `Linear` 权重施加 STDP 规则：`snn1/train/actor_snn.py:7-30`, `snn1/train/stdp.py:4-24`。

## 代码介绍

**目录与文件作用**
- `snn1/__init__.py` 包初始化。
- `snn1/README.md` 项目说明书（本文件）。
- `analysis/`
  - `extract_results.py` 复用主工程结果抽取 `snn1/analysis/extract_results.py:1`。
  - `plot_results.py` 复用主工程结果绘制 `snn1/analysis/plot_results.py:1`。
- `eval/`
  - `datasets.py` 复用主工程数据集获取 `snn1/eval/datasets.py:1-5`。
  - `environment.py` 复用主工程环境设置 `snn1/eval/environment.py:1-5`。
  - `got10k_dataset.py` 本地简单 GOT-10k 序列读取与 GT 解析 `snn1/eval/got10k_dataset.py:5-26`。
  - `metrics.py` 简单 IOU/AO 计算 `snn1/eval/metrics.py:4-19`。
  - `tracker.py` 复用主工程 `trackerlist` 适配 `snn1/eval/tracker.py:1-5`。
  - `run_eval_snn.py` 基于主工程评测流水运行与 AO 汇总 `snn1/eval/run_eval_snn.py:1-24`。
  - `run_got10k_val.py` 运行验证并绘图报告 `snn1/eval/run_got10k_val.py:12-18`。
  - `run_snn_got10k.py` 最小化本地追踪脚本（不依赖评测框架）`snn1/eval/run_snn_got10k.py:1-12`。
  - `aoc_conculate.py` 从 `eval_data.pkl` 快速计算 AUC/Precision/NormPrecision `snn1/eval/aoc_conculate.py:17-22`。
- `models/`
  - `base_backbone.py` 模板/搜索位置编码重建、Token 组织与主干前向 `snn1/models/base_backbone.py:30-101`。
  - `utils.py` 模板/搜索 Token 合并与还原工具 `snn1/models/utils.py:6-37, 40-55`。
  - `layers/patch_embed.py` 图像到 Patch Token 的嵌入层。
  - `ostrack_snn/vit_snn.py` 脉冲化 ViT：PLIF/SpikingAttention/SpikingMlp/BlockSNN/Backbone `snn1/models/ostrack_snn/vit_snn.py:15-184`。
  - `ostrack_snn/ostrack_snn.py` 组装 Backbone+Head 并构建模型 `snn1/models/ostrack_snn/ostrack_snn.py:46-71`。
  - `head.py` 中心头，输出分数图、偏移与尺寸并解码为框 `snn1/models/head.py:15-72, 75-80`。
  - `tracker_snn.py` 追踪器封装、权重加载映射与逐帧推理 `snn1/models/tracker_snn.py:12-31, 32-63`。
- `train/`
  - `run_training_snn.py` 训练入口与分布式初始化、配置加载 `snn1/train/run_training_snn.py:38-71`。
  - `train_script_snn.py` 复用主工程 `LTRTrainer/OSTrackActor` 的完整训练流水 `snn1/train/train_script_snn.py:17-63`。
  - `trainer_snn.py` 轻量示例训练器（演示 SNNActor 用法）`snn1/train/trainer_snn.py:8-23`。
  - `actor_snn.py` 示例演员，计算回归损失并可选执行 STDP 更新 `snn1/train/actor_snn.py:7-30`。
  - `dataloader_snn.py` 简单数据包装（从评测数据集中取两帧）`snn1/train/dataloader_snn.py:31-34`。
  - `stdp.py` STDP 学习规则实现 `snn1/train/stdp.py:4-24`。
- `tools/`
  - `got10k_local_eval.py` 本地 AO 汇总与 CSV/文本报告生成 `snn1/tools/got10k_local_eval.py:23-79`。
  - `got10k_pack_submission.py` 生成 GOT-10k 官方格式的 ZIP 提交包 `snn1/tools/got10k_pack_submission.py:33-93`。
  - `run_got10k_train_iou.py` 基于训练集的 IOU 统计与可视化示例。
- `utils/`
  - `env.py` 本地数据与输出目录约定 `snn1/utils/env.py:4-10`。
  - `image.py` 搜索/模板裁剪与缩放 `snn1/utils/image.py:6-26`。
  - `window.py` 2D 汉宁窗生成 `snn1/utils/window.py:4-8`。
  - `box.py` 边界裁剪 `snn1/utils/box.py:1-7`。
  - `requirements.txt` 依赖列表。

**关键代码解读**
- PLIFNode：参数化泄漏与阈值，STE 代理梯度近似 `snn1/models/ostrack_snn/vit_snn.py:15-35`。
- SpikingAttention：`q/k/v` 经过脉冲化与归一化，注意力以非负相关（ReLU）构建 `snn1/models/ostrack_snn/vit_snn.py:69-89`。
- SpikingMlp：两层全连接与脉冲节点、Dropout 组合 `snn1/models/ostrack_snn/vit_snn.py:92-116`。
- BlockSNN：时间步循环累加残差，兼容 DropPath `snn1/models/ostrack_snn/vit_snn.py:118-137`。
- BaseBackbone：模板/搜索位置编码重建与 Token 合并/还原 `snn1/models/base_backbone.py:30-78, 79-101`。
- CenterPredictor：分数图、偏移与尺寸的解码与框计算 `snn1/models/head.py:49-72`。
- OSTrackSNN.forward_head：从搜索分支特征切片构造卷积特征图并解码 `snn1/models/ostrack_snn/ostrack_snn.py:28-41`。
- TrackerSNN 权重映射：将 `.attn.`/`.mlp.` 命名映射到 SNN 模块名，兼容 ANN 预训练 `snn1/models/tracker_snn.py:17-26`。
- STDP：依据上一层/下一层脉冲活动对 `Linear` 权重增/减 `snn1/train/stdp.py:20-24`。

## 使用说明

**训练**
- 完整流水（建议）：
  - 准备配置文件，例如 `experiments/ostrack/vitb_256_mae_ce_32x4_got10k_ep100.yaml`。
  - 运行：
    - `python snn1/train/run_training_snn.py --config vitb_256_mae_ce_32x4_got10k_ep100 --save_dir .\\output_snn --seed 42`
  - 分布式训练：添加 `--local_rank`（由启动器设置），脚本内部会初始化 NCCL `snn1/train/run_training_snn.py:58-66`。
- 轻量示例（教学用途）：
  - 在 `trainer_snn.py` 中调用 `train(cfg, epochs, save_dir)` 进行最小化训练循环 `snn1/train/trainer_snn.py:8-23`。

**测试与评估**
- 使用评测框架运行 GOT-10k 验证集：
  - `python snn1/eval/run_eval_snn.py`
  - 验证完毕自动生成结果并统计 AO（也可单独调用 tools 汇总）。
- 运行并绘图：
  - `python snn1/eval/run_got10k_val.py`（生成 Success/Precision/NormPrecision 报告）。
- 本地最小化追踪：
  - `python snn1/eval/run_snn_got10k.py`（独立加载序列与逐帧追踪）。
- AO 汇总与提交包：
  - `python snn1/tools/got10k_local_eval.py --tracker ostrack_snn --param vitb_256_mae_ce_32x4_got10k_ep100 --dataset got10k_val --report snn_local_eval`
  - `python snn1/tools/got10k_pack_submission.py --tracker ostrack_snn --param vitb_256_mae_ce_32x4_got10k_ep100 --repetitions 3 --out_root .\\output_snn\\got10k_submission --zip_name ostrack_snn.zip`

**关键参数修改位置**
- 主配置（默认项）：`lib/config/ostrack/config.py`
  - `MODEL.SPIKING`（是否启用脉冲前向；默认 False）`lib/config/ostrack/config.py:13`
  - `MODEL.TIME_STEPS`（时间步数；默认 4）`lib/config/ostrack/config.py:14`
  - `DATA.SEARCH.SIZE` 与 `TEST.SEARCH_SIZE`（搜索区域尺寸）`lib/config/ostrack/config.py:84, 102`
  - `MODEL.BACKBONE.STRIDE`、`HEAD.NUM_CHANNELS` 等结构参数。
- 实验配置（覆盖默认）：`experiments/ostrack/*.yaml`
  - 示例 `vitb_256_mae_ce_32x4_got10k_ep100.yaml` 中可设置：
    - `MODEL.SPIKING: true`、`MODEL.TIME_STEPS: 2` `experiments/ostrack/vitb_256_mae_ce_32x4_got10k_ep100.yaml:33-41`
    - `TEST.SEARCH_SIZE: 224`、`DATA.SEARCH.SIZE` 等尺寸参数 `experiments/ostrack/vitb_256_mae_ce_32x4_got10k_ep100.yaml:1-18, 63-75`。
- 路径配置：`lib/test/evaluation/local.py`（首次运行自动生成模板，需手动填入数据根路径），参考 `lib/test/evaluation/environment.py:113-124`。

**SNN/ANN 切换与权重**
- 训练期：`build_ostrack_snn(cfg, training=True)` 启用脉冲节点与 `time_steps`，允许使用 MAE 预训练初始化：`snn1/models/ostrack_snn/ostrack_snn.py:54-71`。
- 推理期：`TrackerSNN(cfg, checkpoint)` 根据 `cfg.MODEL.SPIKING` 切换脉冲或 ANN 兼容前向；加载 ANN 权重时自动映射到 SNN 模块命名：`snn1/models/tracker_snn.py:15-27`。

**常见问题与建议**
- 搜索尺寸过小会显著影响指标，建议 `TEST.SEARCH_SIZE` 与 `DATA.SEARCH.SIZE` 统一为 320 或 384（与官方设置一致）。
- 若使用 ANN 权重进行 SNN 推理，需注意 `use_neuron=False` 的兼容路径与权重命名映射；若需纯 SNN 前向，请将 `MODEL.SPIKING: true` 并设置合适的 `TIME_STEPS`。
