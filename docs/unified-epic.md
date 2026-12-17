# E3A 的全窗口实体预测

`experiment=epic_unified` 从所有历史帧寻找实体，末帧负责发起查询。该预设独立于 `epic_rgb_anticipation` 和 `epic_visor_temporal`，旧模型仍可用各自的配置加载。

## 训练与验证

在仓库根目录安装当前项目和随仓库提供的 VGGT-Ω。将以下路径换成本机的目录和权重文件。预训练权重应当与仓库中的 VGGT-Ω 结构一致，冻结随机初始化的骨干只能用于接口测试。

```bash
python -m pip install -e . -e third_party/vggt-omega
export EPIC_RGB_ROOT=/path/to/EPIC-KITCHENS
export EPIC_ANNOTATIONS=/path/to/epic-kitchens-100-annotations
export VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_512.pt
# 可选。目录中需有 frame_mapping.json 和 GroundTruth-SparseAnnotations
export VISOR_ROOT=/path/to/VISOR

python tools/run.py train experiment=epic_unified training.epochs=5
python tools/run.py val experiment=epic_unified --checkpoint outputs/epic_unified/last.pt
```

仅用 EPIC 动作标签训练时可执行 `unset VISOR_ROOT`。如果训练窗里没有与 VISOR 精确对齐的人工标注，训练器会提示缺少手部和实例分割监督。检查 `outputs/epic_unified/metrics.json` 的 `loss_counts` 以及验证集的 `epic_dataset_annotated_frame_occurrences`。后者按帧在窗口中出现的次数计算。

直接用 Python 运行时默认使用单个 CUDA 设备、冻结骨干、批量大小 1。初次检查可追加 `training.max_batches_per_epoch=2 evaluation.max_batches=2 output_dir=outputs/unified_check`。断点续训追加 `--checkpoint outputs/epic_unified/last.pt`，并将总轮数设为大于已完成轮数。更改槽位数量或模型结构后重新训练，避免混用实验目录。

## EPIC + VISOR 双卡训练

使用 `experiment=epic_unified_visor` 联合训练动作预判和稀疏掩码。这个配置要求训练窗口实际命中 VISOR 人工标注。如果只有动作标签，仍可使用 `experiment=epic_unified`。训练前请确认安装了项目与随附的 VGGT-Ω，且两张卡均可见。

在仓库根目录设置环境变量。下面的启动脚本已把前三个数据路径设为默认值，其他机器可通过环境变量覆盖。预训练权重请填写本机路径。

```bash
export EPIC_RGB_ROOT=/data2/gaojia/datasets/EPIC-KITCHENS
export EPIC_ANNOTATIONS=/data2/gaojia/code/epic-kitchen/epic-kitchens-100-annotations
export VISOR_ROOT=/data2/gaojia/datasets/EPIC-VISOR/VISOR
export VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_512.pt
export CUDA_VISIBLE_DEVICES=0,1
python -m torch.distributed.run --standalone --nproc-per-node=2 tools/check_ddp.py
bash tools/train_epic_visor.sh training.epochs=5 training.log_every=20
```

通信自检无需数据或预训练权重。它用两个进程比较分布式更新和手算梯度，覆盖单卡缺标、整步无监督、有效标注数不同和最后一批不足两卡。CPU 可在自检命令末尾追加 `--device cpu`。

- 启动脚本使用单机 torchrun。每张卡一个模型副本，当前默认每卡一个窗口，每步通常共两个窗口。增加并行进程数可设置 `NPROC_PER_NODE`。如果单卡显存不足，多卡数据并行仍然要求每张卡能容纳完整模型和本地批次。
- VISOR 根目录要包含 `frame_mapping.json`、`GroundTruth-SparseAnnotations/annotations/train/P01_01.json` 及对应的 `GroundTruth-SparseAnnotations/rgb_frames/train/P01/P01_01/*.jpg` 或 `GroundTruth-SparseAnnotations/rgb_frames/train/P01/P01_01_frame_*.jpg`。视频 ID 以实际子集为准。压缩包需要解压。未对齐帧不提供掩码负例。启动日志中检查 `annotated_frame_occurrences`，每轮检查 `metrics.json` 中的 `loss_counts`。若只抽很少的批次，可能碰不到任何掩码，此时严格模式会报错，需增加采样批次。
- 训练按轮次打乱，最后一批不补重复样本。某一进程没有标注时仍参加梯度同步。每个损失项按所有进程的有效标注数归一化。全局无监督时不更新优化器。多来源任务保持原有加权循环取样策略。
- EPIC 验证按原顺序分片，对各类别的样本数和命中数求和后计算宏召回率。`evaluation.max_batches` 限制全局验证批次数。`training.max_batches_per_epoch` 限制每轮同步训练步数。需要完整录像的动作分割验证保留完整序列。测试预测由主进程顺序导出。
- 只有主进程写 `config.yaml`、`metrics.json`、`last.pt` 和 `best.pt`。每轮结束保存一次。恢复训练需使用相同的进程数、数据路径和优化配置，`training.epochs` 填目标总轮数。验证和测试可用单卡。若主机内存紧张，设置 `loader.num_workers=0`。

```bash
bash tools/train_epic_visor.sh training.epochs=10 --checkpoint outputs/epic_unified_visor/last.pt
python tools/run.py val experiment=epic_unified_visor --checkpoint outputs/epic_unified_visor/best.pt
```

## 输入和监督

- 直接读取 `P01/videos/P01_01.MP4` 或 `.mp4`。同视频的完整帧率 JPEG 目录存在时优先读取 JPEG，目录格式为 `P01/rgb_frames/P01_01/frame_0000000001.jpg`。只选择本地有媒体且属于官方对应划分的视频。通过 `data.sequences.train` 和 `data.sequences.val` 可明确指定子集。
- 默认在动作开始前 1 秒截止，从截止点向前每 0.5 秒采样，共 8 帧，首尾跨度 3.5 秒。按帧率向下取整，跳过历史不足的窗口。MP4 使用解码器报告的帧率和零起始帧号，输出帧号统一为 EPIC 的一起始编号。仅对等帧率原始视频使用此换算。
- 槽位 0、1 分别负责左手和右手，槽位 2 至 33 负责物体。VISOR 同帧手部或已明确穿戴侧的手套使用固定匹配，物体使用 Hungarian 匹配。左右侧不明的手跳过监督。缺标帧不产生负例。只有确认人工标注帧完整覆盖两只可见手时，才设置 `data.visor_exhaustive_hands=true`，此时未出现的一侧可作为负例。手未接触物体与手不可见是两种状态。
- `model.entity_num_classes` 默认为 0。启用辅助类别损失时设为大于最大物体 `class_id` 的整数，类别索引沿用 VISOR 原始编号。此选项与预判头的未来名词词表独立。
- EPIC 的动词和名词组合只监督动作类别。EPIC 预设关闭事件时间和目标实例的直接监督。帧级 VISOR 标注也不能保证一个物体在不同帧拥有相同标注 ID。验证实例级预测还需要独立核验目标与轨迹的对应。

## 模型与输出

第 14、20 层在帧内读取特征，再将实体按槽位排成 `[B*K,T,D]` 执行窗口内的双向时间注意力，随后写回场景寄存器。整个观察窗处于截止点之前。默认不使用跨窗记忆，也不根据末帧重排历史槽位。

三维实体中心在窗口第一相机坐标系内计算。关系打分加入基于相对偏移、距离、接近速度和运动有效位的偏置。无效实体对贡献零偏置。这些量具有窗口相对尺度。

预测头使用末帧状态和一个共享学习向量读取同槽位历史。可见性影响末帧查询和历史权重。推理时整窗均低于 `model.geometry.visibility_threshold` 的物体会被排除。手仅提供上下文。为保留槽位索引，`future_target_logits` 的 35 个位置中前两项恒为负无穷，最后一项表示目标未定位。训练时不要直接对所有目标 logits 求均值。

`hand_visible` 为逐帧左右手可见状态。输出的分割、二维框和三维中心沿用全体实体的同一槽位顺序，读取中心需检查 `entity_center_valid`。验证指标包括指定左右槽位的 `hand_mask_recall` 和已确认缺席样本的 `hand_absent_fpr`。分母为零时输出 null。预测 JSONL 包含实体角色、末帧的目标槽位和该槽对应的动词。

## 对照实验

每次独立改变一项并使用新的 `output_dir`。以下开关分别关闭跨帧交互、末帧查询读取、三维关系偏置和专用手槽。关闭关系偏置仍保留几何骨干和几何提示。

```bash
python tools/run.py train experiment=epic_unified model.entity_temporal_attention=false output_dir=outputs/no_temporal
python tools/run.py train experiment=epic_unified model.forecast_last_query=false output_dir=outputs/no_last_query
python tools/run.py train experiment=epic_unified model.entity_pair_bias=false output_dir=outputs/no_pair_bias
python tools/run.py train experiment=epic_unified model.num_hand_queries=0 output_dir=outputs/no_hand_slots
```

运行 `python -m pytest -q tests/test_unified.py` 检查合成 MP4 取帧、稀疏标注对齐、缺标、遮挡、梯度和预测导出。端到端测试使用缩小宽度的 VGGT-Ω 和随机初始化权重。模型宽度随检查点保存。官方预训练模型保持默认的 `model.backbone_embed_dim=1024`，仅在小规模接口测试时使用 64。

## 数据自检

安装项目后，在仓库根目录运行 `python tools/check_datasets.py`。该脚本在 CPU 上逐个检查 EPIC 训练和验证划分，统计包含至少一帧精确匹配标注的窗口数，并各解码一个窗口。正例手帧数和前景像素数仅代表抽样窗口。未命中的验证窗口仍用于动作评估。

脚本独立检查 `HOI4D_ROOT`（默认 `/data2/gaojia/datasets/HOI4D`），按相对序列路径匹配文件。每段优先读取 `2Dseg/mask`，其中没有 PNG 时尝试 `2Dseg/shift_mask`，按原调色板解析。请叠图核对后再使用新布局训练。深度计数仅包含预期位置的 AVI，分卷不会自动解压。HOI4D 的检查结果独立于 EPIC + VISOR 训练，后者不需要深度文件。

## EPIC 实例监督实验

`epic_grounded` 继承双卡配置，使用独立输出目录 `outputs/epic_grounded`，保留 `epic_unified_visor` 用于对照。类别头大小按训练划分所选视频的 VISOR 原始 class_id 最大值加一确定，与 EPIC noun_class 分开。更换类别头后从预训练骨干开新实验。

在已安装依赖的环境中设置上文的 VGGT_OMEGA_CHECKPOINT，然后执行

```bash
python tools/check_datasets.py
python -m torch.distributed.run --standalone --nproc-per-node=2 tools/check_ddp.py
E3A_EXPERIMENT=epic_grounded bash tools/train_epic_visor.sh training.epochs=1
```

### 监督来源

- 训练时，EPIC CSV 的 noun 与历史帧中非手物体的 VISOR name 去首尾空格、忽略大小写后精确匹配。以最近一次出现该名称的已标注帧为准，同帧有多个同名候选时跳过。名称只参与构造标签。此启发式不能确认未来接触的是同一实例。损失 future_weak_target 权重为 0.2，可用 data.epic_weak_grounding=false 关闭。
- 可选的 EPIC_TARGETS 指向人工核对的 JSONL 文件，每个 narration_id 至多一行。sample_id 对应 EPIC 的 narration_id。image 必须来自当前观测窗口内精确映射的 VISOR 标注帧。target_object_id 是该帧 VISOR JSON 中物体的 id。指定人工记录时，该窗口不再使用名称弱标签。以下仅演示格式，实际值需核对原图、掩码和动作。

```json
{"sample_id":"P01_01_42","image":"P01_01_frame_0000001234.jpg","target_object_id":"b","absent_hands":["right"],"exhaustive_objects":false}
```

- target_object_id、absent_hands 和 exhaustive_objects 可以分别省略。只把确认未出现的手列入 absent_hands。仅当所有可见物体都已标出时填写 exhaustive_objects=true。其他未匹配物体保持未知。若未匹配物体的二值掩码与已匹配物体真值的 IoU 至少为 0.8，会对重复查询施加可见性惩罚，权重为 0.1。该项可用 training.loss.duplicate=0 关闭。
- 人工目标损失 future_target 权重为 1。训练沿用分割的逐帧指派。验证按目标所在帧的 IoU 匹配，排除手槽。future_target_recall_at_1 和 future_target_recall_at_5 使用目标边缘概率排名，场景选项占用名次。future_target_accuracy 仍按目标与动词的联合最大概率计算。没有人工目标时，定位指标为空，观察 future_target_count。模型选择沿用动作 Top-5 宏召回率。
- 核对自检中的 weak_targets、verified_targets、links_outside_windows 和训练日志中的 loss_counts。自检统计候选窗口，实际损失还要求掩码缩放后存在可匹配像素。EPIC_TARGETS 可同时包含训练及验证记录，按各自 sample_id 读取。保留原始划分，避免同一视频出现在训练和验证中。

## EPIC、VISOR 和 EntitySeg 联合实验

使用原图版 EntitySeg 的三份训练 JSON 和一份验证 JSON。运行前保留原始标注和图片。首次建立共享 SQLite 索引需要额外几 GB 空间。每个进程按需读取一张图像的 RLE。修改标注后使用 `--rebuild` 重建索引。

```bash
python -m pip install "ijson>=3.2,<4" "pycocotools>=2.0.7,<3"
export ENTITYSEG_ROOT=/data2/gaojia/datasets/EntitySeg
python -u tools/prepare_entityseg.py
```

先检查数据目录的 preview_train.jpg 和 preview_val.jpg，左侧为 RGB，右侧为实例叠图。超过 32 和 64 个实例的统计基于缩放前的非忽略标注，缩放可能使小物体消失。训练时每张 EntitySeg 图片只构成一个时间步，忽略 crowd、remove 及重叠区域。物体匹配排除两个手槽，保留类别 0 的实体。EntitySeg 不参与 VISOR 类别分类、接触和未来动作损失。

设置上文的 VGGT_OMEGA_CHECKPOINT 后启动双卡。默认每两步分别使用一批 EPIC 和一批 EntitySeg，沿用 EPIC 原有的 8 帧采样和稀疏 VISOR 监督。每轮步数取两套加载器长度之和，较短的数据源可循环。按 EPIC 动作指标选择模型。

```bash
E3A_EXPERIMENT=epic_entityseg bash tools/train_epic_visor.sh training.epochs=1
```

输出位于 outputs/epic_entityseg。比较基线时需同时报告每种来源的更新次数。EntitySeg 的 mask_recall 是按当前 IoU 阈值计算的召回率，不能直接作为官方 AP。
