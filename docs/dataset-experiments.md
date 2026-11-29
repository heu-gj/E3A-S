# E3A-S 数据集实验

| 实验配置 | RGB 与监督 | 可报告的指标 |
| --- | --- | --- |
| `visor_masks` | 从解压目录读取稀疏 JPEG，载入同帧人工多边形 | 标注实例的 Mask Recall、Box Recall |
| `epic_visor_verbs` | 从同一目录读取观察帧。`frame_mapping.json` 和 EPIC-100 官方 FPS 提供原视频时间，CSV 提供官方划分、动作开始时间和 `verb_class` | 本地稀疏子集的动词 Top-5 宏召回率、词表覆盖和平均截止点滞后 |
| `epic_visor_actions` | 沿用相同的稀疏观察窗，额外使用 EPIC-100 CSV 的 `noun_class` | 本地动词、名词及动词–名词组合的 Top-5 宏召回率 |
| `egoexo_identity` | Ego-Exo4D 对齐后的第一视角 RGB 与 Relations 实例 Mask，按同一 take 和相机中的 track ID 建立双窗 | 跨窗身份延续率、首窗身份匹配覆盖率、Mask Recall |

## EPIC-100 与 VISOR

本地 VISOR 默认根目录是 `E3A-S/data/VISOR`。RGB 目录为 `GroundTruth-SparseAnnotations/rgb_frames/<split>/<participant>/<video>/*.jpg`。同一根目录还包含 `frame_mapping.json` 和 `GroundTruth-SparseAnnotations/annotations`。默认沿用原数据目录的映射和标注，可通过 `VISOR_ROOT` 指向同结构目录。

VISOR 单独评估使用 VISOR 官方划分和图像自身帧号，人工 Mask 在每帧独立分配槽位。稀疏预判使用 EPIC-100 官方视频划分，从 VISOR 的 train 和 val 图像中选取有映射的观察帧。默认观察两张映射后的帧，最晚帧时间小于或等于动作开始前 1 秒，最早帧至多比这个截止点早 5 秒。

单独做 VISOR 逐图评估时，可设 `data.frames_per_window=1` 和 `data.window_stride=1`，覆盖各视频末尾的单张图像。

本地默认配置索引到 15,853 个训练片段（127 个视频）、2,103 个验证片段（29 个视频）、4,150 个无标签测试片段（21 个视频）。测试预测附带 `narration_id` 对应的 `sample_id`、实际 RGB 截止时间、协议截止时间和动词排序。Top-5 宏召回率在本地验证真值类别上平均，训练词表外的真值计为未命中。验证和测试覆盖的是满足稀疏观察条件的片段，分数与官方连续视频的 Verb、Noun、Action 排行榜分开报告。

如果 VISOR 权重将用于 EPIC 实验，在 VISOR 的训练和验证配置中设置 `data.hold_out_epic_eval=true`。该开关根据 EPIC 验证和测试 CSV 留出相应视频，包括 VISOR 训练划分中的 19 个 EPIC 验证视频。

同一实验同时训练 `visor` 和 `epic_visor` 时，EPIC 训练只从 VISOR 的 train 图像目录取帧。这样可把本地与 EPIC 训练划分相交的 32 个 VISOR 验证视频排除在联合训练之外。独立的 EPIC 实验继续使用上面的 15,853 个训练片段。

[VISOR 数据与标注](https://epic-kitchens.github.io/VISOR/site) · [EPIC-100 官方预判协议](https://github.com/epic-kitchens/epic-kitchens-100-annotations#action-anticipation-challenge)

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

正式实验用 `experiment=joint_egocentric`，填写 `sources.hoi4d.sequences` 后指定训练预算。默认按 HOI4D、VISOR、Ego-Exo4D 的 2:1:1 比例取批，第一 epoch 冻结 VGGT-Ω，后续解冻第 20 层起的骨干和原生预测头。需要切换实验时可修改 `source_weights`、`training.backbone_warmup_epochs`、`training.backbone_train_from_layer`。每个数据源单独验证，并用 `selection_source` 选择最佳模型的评估来源。checkpoint 保存构建模型需要的设置。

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

`data.target_annotations` 继续接收核验后的 JSONL。每行的 `sequence_id`、`event_start_sec`、`verb` 和 `target_instance_id` 标识未来动作及目标。对已核验的多候选样本，加上包含目标在内、至少两个不同正整数的 `candidate_instance_ids`。只有这些候选均在截止点前的标注中可见，评估才计入 `verified_multi_candidate_count`。关联由独立核验提供，评估按预测 Mask 取得槽位对应。此工作区仍需提供正式核验列表。
