# E3A-S 数据集实验

| 实验配置 | RGB 与监督 | 可报告的指标 |
| --- | --- | --- |
| `visor_masks` | 从解压目录读取稀疏 JPEG，载入同帧人工多边形 | 标注实例的 Mask Recall、Box Recall |
| `epic_visor_verbs` | 从同一目录读取观察帧。`frame_mapping.json` 和 EPIC-100 官方 FPS 提供原视频时间，CSV 提供官方划分、动作开始时间和 `verb_class` | 本地稀疏子集的动词 Top-5 宏召回率、词表覆盖和平均截止点滞后 |
| `epic_visor_actions` | 沿用相同的稀疏观察窗，额外使用 EPIC-100 CSV 的 `noun_class` | 本地动词、名词及动词–名词组合的 Top-5 宏召回率 |
| `epic_visor_temporal` | 沿用 `epic_visor_actions` 的两帧稀疏采样，启用跨帧关联、三维相对运动和时序 Query | 在同一稀疏子集上比较动作 Top-5 宏召回率 |
| `epic_rgb_anticipation` | 从原始帧率的 EPIC JPEG 采样 8 帧，可选配同帧 VISOR 标注 | 动作 Top-5 宏召回率、样本覆盖、实际截止滞后 |
| `egoexo_identity` | Ego-Exo4D 对齐后的第一视角 RGB 与 Relations 实例 Mask，按同一 take 和相机中的 track ID 建立双窗 | 跨窗身份延续率、首窗身份匹配覆盖率、Mask Recall |

## EPIC-100 与 VISOR

本地 VISOR 默认根目录是 `E3A-S/data/VISOR`。RGB 目录为 `GroundTruth-SparseAnnotations/rgb_frames/<split>/<participant>/<video>/*.jpg`。同一根目录还包含 `frame_mapping.json` 和 `GroundTruth-SparseAnnotations/annotations`。默认沿用原数据目录的映射和标注，可通过 `VISOR_ROOT` 指向同结构目录。

VISOR 单独评估使用 VISOR 官方划分和图像自身帧号，人工 Mask 在每帧独立分配槽位。稀疏预判使用 EPIC-100 官方视频划分，从 VISOR 的 train 和 val 图像中选取有映射的观察帧。默认观察两张映射后的帧，最晚帧时间小于或等于动作开始前 1 秒，最早帧至多比这个截止点早 5 秒。

单独做 VISOR 逐图评估时，可设 `data.frames_per_window=1` 和 `data.window_stride=1`，覆盖各视频末尾的单张图像。

本地默认配置索引到 15,853 个训练片段（127 个视频）、2,103 个验证片段（29 个视频）、4,150 个无标签测试片段（21 个视频）。测试预测附带 `narration_id` 对应的 `sample_id`、实际 RGB 截止时间、协议截止时间和动词排序。Top-5 宏召回率在本地验证真值类别上平均，训练词表外的真值计为未命中。验证和测试覆盖的是满足稀疏观察条件的片段，分数与官方连续视频的 Verb、Noun、Action 排行榜分开报告。

`experiment=epic_visor_actions_432x768` 在动作开始前 1 秒截止，往前最多 8 秒取 8 张 VISOR 图像。本地覆盖 2,886 个训练片段和 131 个验证片段。带完整动词和名词标签的片段另外监督二者在同一槽位上的联合概率，权重为 `anticipation.action_weight`。

如果 VISOR 权重将用于 EPIC 实验，在 VISOR 的训练和验证配置中设置 `data.hold_out_epic_eval=true`。该开关根据 EPIC 验证和测试 CSV 留出相应视频，包括 VISOR 训练划分中的 19 个 EPIC 验证视频。

同一实验同时训练 `visor` 和 `epic_visor` 时，EPIC 训练只从 VISOR 的 train 图像目录取帧。这样可把本地与 EPIC 训练划分相交的 32 个 VISOR 验证视频排除在联合训练之外。独立的 EPIC 实验继续使用上面的 15,853 个训练片段。

[VISOR 数据与标注](https://epic-kitchens.github.io/VISOR/site) · [EPIC-100 官方预判协议](https://github.com/epic-kitchens/epic-kitchens-100-annotations#action-anticipation-challenge)

## 基于 VGGT-Ω 的时序动作预判

已有稀疏 VISOR 数据时，先固定原来的两帧采样，比较基线和时序模型。在仓库根目录运行以下命令。将 `EPIC_ANNOTATIONS` 设为官方 CSV 目录，将 `VISOR_ROOT` 设为上述 VISOR 目录，将 `VGGT_OMEGA_CHECKPOINT` 设为预训练权重文件。两个配置默认都冻结主干，未指定权重时会冻结随机初始化的主干。

```bash
python tools/run.py train experiment=epic_visor_actions training.max_grad_norm=1.0
python tools/run.py train experiment=epic_visor_temporal
python tools/run.py val experiment=epic_visor_temporal --checkpoint outputs/epic_visor_temporal/best.pt
```

若已按原始帧率解压 EPIC RGB，将 `EPIC_RGB_ROOT` 指向含有 `P01/rgb_frames/P01_01/frame_0000000001.jpg` 或 `P01_01/frame_0000000001.jpg` 的目录。保留官方帧号，从 1 开始。此配置需要 `EPIC_ANNOTATIONS` 和 `EPIC_RGB_ROOT`。可选的 `VISOR_ROOT` 用于查询同帧掩码，未提供时只使用动作标签和几何自监督。图像须与原始视野一致，允许缩放，不能先裁剪。

```bash
python tools/run.py train experiment=epic_rgb_anticipation
python tools/run.py val experiment=epic_rgb_anticipation --checkpoint outputs/epic_rgb_anticipation/best.pt
```

默认在动作开始前 1 秒截止，每隔 0.5 秒向前取一帧，共 8 帧。每个采样点使用不晚于该时刻的原始帧，时间按 `(帧号 - 1) / FPS` 计算。调整 `data.epic_sample_period_sec` 控制间隔，保留 `data.frame_stride=1`。历史不足、超出 `data.epic_lookback_sec` 或指定 JPEG 缺失的窗口会被跳过。只有 `frame_mapping.json` 精确映射到所选 EPIC 帧的 VISOR 多边形才参与监督，未匹配的像素不参与实体损失。

### 先检查实际覆盖

```python
from e3a.config import load_config
from e3a.data.loader import build_dataset

config = load_config("configs", overrides=["experiment=epic_rgb_anticipation"])
for split in ("train", "val"):
    print(split, build_dataset(config, split).coverage)
```

`official_actions` 是官方划分的总数，`windows` 是可用样本数，`unique_rgb_windows` 按视频和完整帧号序列去重。`conflicting_rgb_windows` 统计同一组 RGB 对应不同动作标签的组数，组内协议截止点可能不同。`annotated_frame_occurrences` 统计实际匹配到标注的帧次，重复窗口分别计数。完整 RGB 模式额外记录 `missing_rgb_windows` 和 `insufficient_history`。验证输出的 `epic_dataset_*` 覆盖整个数据划分，`mean_epic_cutoff_lag_sec` 仅对已评估窗口取平均。

### 模型与消融

| 参数 | 作用 |
| --- | --- |
| `model.forecast_align_slots` | 用预测掩码池化 VGGT-Ω 稠密特征，以最后一帧的槽位为锚点，结合余弦相似度与可见性对历史槽位做软匹配。原始分割输出保持逐帧顺序。启用持久记忆时保留已有身份绑定。 |
| `model.forecast_pair_motion` | 将实体间三维偏移、距离及接近速度注入预测特征。以窗口内有效中心到参考相机的距离中位数归一化，速度按真实秒差计算。跳过无效中心和没有明确匹配的历史中心。需要 `model.geometry.enabled=true` 和 `model.geometry.use_hints=true`。 |
| `model.forecast_layers` | 大于 0 时，每个实体的可学习 Query 读取观测历史。输入含相对协议截止时刻的时间差和可见性。设为 0 可单独保留软匹配或运动特征。 |

以下命令保持数据、几何辅助损失和训练设置一致，逐项加入模块。每次训练写入独立目录，保持相同的随机种子、轮数和验证样本。最后一组使用上面的 `epic_visor_temporal` 默认配置。

```bash
python tools/run.py train experiment=epic_visor_temporal model.forecast_layers=0 model.forecast_align_slots=false model.forecast_pair_motion=false output_dir=outputs/epic_geometry
python tools/run.py train experiment=epic_visor_temporal model.forecast_layers=0 model.forecast_pair_motion=false output_dir=outputs/epic_align
python tools/run.py train experiment=epic_visor_temporal model.forecast_pair_motion=false output_dir=outputs/epic_time
```

比较 `future_action_top5_macro_recall` 时同时报告可用样本数和词表覆盖率。稀疏与原帧采样对应的样本集合通常不同，评估采样收益时应另在共有的 `sample_id` 上比较。EPIC 的动词和名词标签无法确定唯一物理实例。软匹配可能把相似物体合并，也可能漏掉末帧被遮挡的物体。运动特征表示相对尺度，不能解释为米每秒。

## Ego-Exo4D

适配器按官方 Relations 分割文件加载 take，仅选具有本地第一视角 RGB 和相应 Mask 的录制。对于已下载的 448 像素视频，保留原对齐帧号和视频 FPS。跨窗评估先用第一窗 GT Mask 建立预测槽的身份对应，再在第二窗新增帧上核对重新被标注的实例。启用记忆时以预测的持久 ID 核对身份，关闭记忆时测量槽位索引的一致性。

本地初次盘点找到 790 个训练 take 和 208 个验证 take。当前适配器也保留标注者明确记录缺席的帧，使用 `build_dataset(config, split).coverage` 查看配置对应的窗口数。Relations 测试分割的 366 个 take 在当前路径里均未找到可用的第一视角视频。

四组消融使用同一批双窗、相同的随机种子与几何辅助监督，分别改变显式几何提示和持久记忆。单独评估跨窗 Sim(3) 时，用完整 `egoexo_identity` 配置对照四格中的几何提示与记忆均启用组。Relations 提供标注实例的身份监督。Ego4D STA 的未来交互、TTC 和按帧对齐的实体未来三维真值仍需要各自的数据。

[Ego-Exo4D Relations 格式](https://docs.ego-exo4d-data.org/annotations/relations/) · [Ego4D Forecasting](https://ego4d-data.org/docs/benchmarks/forecasting/)

同步跨相机实验可使用 `experiment=egoexo_correspondence`。默认每个时刻输入一对同步的 ego/exo RGB，按官方标注的物理实例共享槽位训练。评估分别在两个视角匹配预测 Mask，并统计同一实例被分配到同一槽的比率。该指标对应 E3A 的双视图联合输入协议。 [Ego-Exo4D Correspondence](https://docs.ego-exo4d-data.org/benchmarks/relations/correspondence/)

## 三源联合训练

```python
from e3a.config import load_config
from e3a.runner import build_model, train, val

config = load_config("configs", overrides=["experiment=joint_egocentric_smoke"])
model = build_model(config)
result = train(config, model=model)
print(result.epochs[-1].source_steps)
print(result.epochs[-1].source_loss_counts)
print(val(config, checkpoint=result.last_checkpoint, source="egoexo").metrics)
```

正式实验用 `experiment=joint_egocentric`，填写 `sources.hoi4d.sequences` 后指定训练预算。该预设使用 CUDA。默认按 HOI4D、VISOR、Ego-Exo4D 的 2:1:1 比例取批，第一 epoch 冻结 VGGT-Ω，后续解冻第 20 层起的骨干和原生预测头。需要切换实验时可修改 `source_weights`、`training.backbone_warmup_epochs`、`training.backbone_train_from_layer`。每个数据源单独验证，并用 `selection_source` 选择最佳模型的评估来源。checkpoint 保存构建模型需要的设置。

VISOR 自动关闭记忆并监督当前帧手–物接触，接触标签区分有标注目标、无接触、接触未标注目标。HOI4D 的原始局部 Mask ID 只用于窗内监督。Ego-Exo4D 监督跨窗身份及官方确认的实例缺席，只有当前相机已登记的轨迹均有标注时才监督 Patch 背景。长窗可以用 `episode_windows` 设置，失活身份仅在外观证据满足阈值时恢复，过期槽位复用时分配新 ID。 [VISOR 接触标注格式](https://github.com/epic-kitchens/VISOR-VIS)

## 在 Python 中运行

在 `e3a` 环境使用本地 VGGT-Ω 源码。Ego-Exo4D 的 RLE 解码额外需要 `python -m pip install -e '.[egoexo]'`。使用 `VGGT_OMEGA_CHECKPOINT` 环境变量或 `config.model.backbone_checkpoint` 指定本地权重。三个数据根目录可以在数据 YAML 或 Python 配置中修改。

首次检查可设置 `training.max_batches_per_epoch=1` 和 `evaluation.max_batches=1`。默认冻结骨干，用 `training.freeze_backbone=false` 启用联合微调。

```python
from e3a.config import load_config
from e3a.data import build_dataloader, build_dataset
from e3a.experiments import geometry_memory_ablation
from e3a.runner import test, train, val

config = load_config("configs", overrides=["experiment=epic_visor_verbs"])
print(build_dataset(config, "val").coverage)
batch = next(iter(build_dataloader(config, split="train")))
print(batch["rgb"].shape, batch["cutoff_sec"], batch["protocol_cutoff_sec"])

result = train(config)
validation = val(config, checkpoint=result.last_checkpoint)
predictions = test(config, checkpoint=result.last_checkpoint)

identity = load_config("configs", overrides=["experiment=egoexo_identity"])
for name, run in geometry_memory_ablation(identity).items():
    result = train(run)
    print(name, result.validation.metrics)
```

## 逐帧推理

```python
from e3a import E3AStream

stream = E3AStream(model.eval(), window_size=8)
prediction = stream.step(rgb_frame, timestamp_sec)
print(prediction.frame["mask_logits"].shape, prediction.forecast.keys())
```

传入已经放到模型设备上的 `[B, 3, H, W]` RGB 张量。每次调用只公开当前帧的结果，并在内部保留最近窗口和实体记忆。切换录制时调用 `stream.reset()`。每步以当前帧为截止点重新编码观察窗。

## HOI4D 核验多候选子集

`data.target_annotations` 接收核验后的 JSONL。每行的 `sequence_id`、`event_start_sec`、`verb` 和 `target_instance_id` 标识未来动作及目标。对多候选样本，加上包含目标在内、至少两个不同正整数的 `candidate_instance_ids`。核验时结合观察窗的 RGB、候选 Mask，以及截止后的实际交互，排除手、同一物体的部件和目标不明确的事件。模型输入截止于观测窗口末帧。

HOI4D 多候选评估以完整末窗的观测标注判定候选资格，包含与前窗重叠的源帧。逐帧 Mask、框和几何监督继续用新增帧去重。评估用预测 Mask 建立对应，并通过源帧和实体 ID 检查同一槽位是否已经换过实体。漏检、未定位和槽位回收后的旧目标仍计入已核验样本的分母。结果分别报告目标准确率、目标与动词联合准确率、匹配覆盖率和未定位率。末帧有 Mask 标注的样本还按目标在末帧可见、仅在更早帧可见分组。后一组反映可用标注，物理遮挡原因仍由核验记录确认。

使用同一套训练、验证和测试录像分割，同一份核验文件和同一训练预算，运行 `geometry_memory_ablation(config)` 生成四组配置。四组保留相同的骨干和几何辅助监督，关闭跨窗 Sim(3) 对齐。建议分别公布截止点数量和独立录像数量。同一事件在不同截止点可能出现多次。

## HOI4D Action Segmentation

`experiment=hoi4d_action_segmentation` 在 CUDA 上启用逐帧动作头，默认输入 `432×768`。PyCharm 或其他 Python 会话通过 `load_config("configs", overrides=["experiment=hoi4d_action_segmentation"])` 加载，使用同一套 `train(config)`、`val(config, checkpoint=...)` 和 `test(config, checkpoint=...)` 入口。通用实验也可设 `segmentation.enabled=true`，通过 `data.supervise_segmentation=false` 排除特定 HOI4D 来源。动作预判和动作分割可以同时启用，其他数据源继续按自己的标注训练。分割损失权重是 `segmentation.weight`。

使用原始 HOI4D 时，在 `data.sequences.train/val/test` 提供互斥的原始录像 ID。模型从训练录像建立独立分割词表，逐帧监督来自 `action/color.json`。明确标注的 `rest` 和 `stop` 保留在分割词表。未标注的时间和有冲突的标签不参与损失与评分。训练词表外的验证类别计为误差。只有动作标签的录像仍可参与训练。

启用跨窗记忆时，观察窗少于 `data.episode_windows` 的录像使用实际可用的窗口数，并按窗口数分别组批。

使用挑战赛数据时，将经核验的 RGB 对齐文件设置为 `data.segmentation_manifest`，也可通过 `HOI4D_ACTION_SEGMENTATION_MANIFEST` 指定。该 JSON 包含以下字段。

| 字段 | 内容 |
| --- | --- |
| `official` | 布尔值。为 `true` 时校验 19 类、2,971 条 Train 与 Val 合计序列、892 条 Test 序列以及每段 150 个采样点。 |
| `labels` | 字符串数组，按挑战赛类别数字 ID 排列，名称小写。 |
| `splits` | `train`、`val`、`test` 三个有序数组，每条记录包含 `sequence_id` 与 `frame_indices`。Train 和 Val 还需提供 `labels`，即每个位置的数值真值。无标签 Test 可以省略该字段。 |

每条记录的 `frame_indices` 是映射到原始 RGB 的零基帧号。Test 数组按官方 HDF5 行序排列。官方 Train 内固定抽取 Val，公开所用清单。完整录制的 RGB 路径与既有 HOI4D 数据加载器一致。项目页提供挑战数据入口，官方测试 RGB 对齐和官方行序需通过对应数据核验。[HOI4D Action Segmentation](https://github.com/hoi4d/HOI4D_ActionSeg)

验证将重叠窗的 logits 按源帧合并，按完整录像报告 Acc、Edit、F1@10/25/50。单独训练分割时按验证 F1@50 选 checkpoint。测试输出 `action_segmentation_predictions.jsonl`，包含源帧、类别和动作区间。官方模式还输出 `pred.npy`，形状为 `(892, 150)`。场景特征对照可设 `model.segmentation_use_entities=false` 和 `model.write_scene_registers=false`。
