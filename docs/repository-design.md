# E3A-S 仓库设计

E3A-S 使用一个可安装的 `e3a` 包。`e3a.E3A` 是完整模型，`e3a.runner` 提供 `train`、`val` 和 `test`。仓库根目录放实验配置、命令行入口和第三方源码。研究架构沿用统一实体 Transformer 设计，首版从真实 HOI4D 样本验证，再接入 EPIC-KITCHENS 与 Ego4D。

目录组织参考 VGGT-Ω 的 Hydra 训练配置与模型包，以及 MOTR 把视频数据、模型和实验入口分开的做法。E3A-S 的关键接口是观察窗输入、实体记忆和预测结果，训练与推理共用同一个模型前向接口。 [VGGT-Ω 训练仓库](https://github.com/facebookresearch/vggt-omega/tree/main/training) · [MOTR 官方实现](https://github.com/megvii-research/MOTR)

## 目录

下列目录树描述首版实现的目标结构。按跑通路径逐步创建文件。

```text
E3A-S/
├── README.md
├── pyproject.toml
├── configs/
│   ├── config.yaml
│   ├── data/hoi4d.yaml
│   ├── model/e3a.yaml
│   └── experiment/hoi4d_smoke.yaml
├── src/e3a/
│   ├── __init__.py
│   ├── config.py
│   ├── runner.py
│   ├── data/
│   │   ├── datasets/hoi4d.py
│   │   ├── windows.py
│   │   ├── collate.py
│   │   └── loader.py
│   ├── models/
│   │   ├── e3a.py
│   │   ├── backbones/vggt_omega.py
│   │   ├── entity_interaction.py
│   │   ├── entity_memory.py
│   │   └── heads/
│   │       ├── coarse_geometry.py
│   │       ├── entity.py
│   │       ├── relation.py
│   │       └── anticipation.py
│   ├── training/
│   │   ├── loop.py
│   │   ├── matching.py
│   │   └── losses.py
│   └── evaluation/
│       ├── loop.py
│       └── metrics.py
├── tools/run.py
├── tests/
├── docs/repository-design.md
└── third_party/
```

## 各包的职责

| 路径 | 职责 |
| --- | --- |
| `data/datasets/hoi4d.py` | 将源视频、时间戳和标注转换成统一的样本字段。参考旧仓库已经核验的索引、解码和有效位逻辑，按 E3A-S 的接口迁入必要部分。后续数据源各有一个独立的 Dataset 文件 |
| `data/windows.py` | 从源视频索引构造观察窗和相邻窗口对。管理真实时间、预测截止点和重叠观测。按视频先划分，再生成窗口 |
| `data/collate.py` 和 `data/loader.py` | `collate.py` 整理同一批次中的视频与变长标注。`loader.py` 创建 PyTorch DataLoader，集中管理 batch、shuffle、workers 和多卡 sampler |
| `models/e3a.py` | 定义完整的 `E3A(nn.Module)`。`E3A.__init__` 构建并持有模型组件，`E3A.forward` 编排整条前向 |
| `models/backbones/vggt_omega.py` | VGGT-Ω 的适配边界。负责加载权重、提取特征、在指定层调用实体交互，以及维持 Camera/Dense head 的接口 |
| `models/entity_interaction.py` | 实体读取 Patch、Scene Registers 和粗几何，并将实体状态写回 Scene Registers。第 14、20 层共享同一套交互实现，参数是否共享由实验设计决定 |
| `models/entity_memory.py` | 定义 `EntityMemory`，维护离散 ID、身份特征、动态状态和观测有效性。窗口内部细化只产生观测提案，窗末提交一次 |
| `models/heads/` | 定义第 11 层粗几何、实体 Mask/Box 与状态、实体对关系，以及未来交互预测。关系头从共享实体特征解码关系，供预测头使用 |
| `training/` | 管训练步骤、反向传播、匹配和按标注有效位计算损失。Matcher 的结果用于训练监督。Optimizer、混合精度和 checkpoint 使用 PyTorch 接口 |
| `evaluation/` | 验证和测试共用评估循环，计算独立轨迹身份与交互预测指标，并按数据协议导出预测。引入公开基准时，优先调用其官方评分器 |
| `config.py` | 定义 `ModelConfig`、`RunConfig` 和 `load_config`。Python 构造参数和 YAML 配置汇入同一套配置类型 |
| `runner.py` | 提供可直接调用的 `train`、`val`、`test`。按阶段构建或接收 `E3A`，加载对应数据划分并调用训练或评估循环 |
| `tools/run.py` | 命令行入口。解析阶段和配置，把工作交给 `e3a.runner` |

## 完整模型 `E3A`

公开导入为 `from e3a import E3A`，实现集中在 `models/e3a.py`。`E3A(model_config)` 构建 VGGT-Ω 骨干及其原生几何头、时间编码与实体查询、粗几何头、实体交互层、实体记忆更新模块、实体解码头、关系头和行为预测头。各子模块由 `E3A` 注册，统一参与设备迁移、权重保存和训练模式切换。

`E3A.forward(rgb, frame_timestamps_sec, memory=None)` 接收 `[B,T,3,H,W]` RGB 和 `[B,T]` 时间戳，返回 `(predictions, memory_out)`。前向在第 11 层读取粗几何，在第 14、20 层进行实体交互并写回 Scene Registers，解码场景几何、实体与关系，再用窗末实体状态预测未来目标、动词与交互时间。记忆更新模块持有学习参数，单个 episode 的 `EntityMemory` 作为前向输入输出传递。跨窗 Sim(3) 到启用阶段再增加 `geometry/alignment.py`。

同一训练样本可含按时间排序的两窗。训练循环把第一窗返回的记忆传给第二窗，并保留两窗的反向路径。调用方在 episode 切换时用空记忆开始新序列。模型前向读取观察窗 RGB、时间戳和上一窗记忆，标签、未来信息和数据集来源供训练损失或评分使用。首版同批使用等长真实观察窗，标注缺失用独立有效位表示。

## Python 与命令行入口

| Python API | 行为 |
| --- | --- |
| `train(config, *, model=None)` | 读取训练和验证划分。直接训练传入的 `E3A` 实例，未传模型时构建实例。返回训练结果，包括可用的 checkpoint 路径和验证指标 |
| `val(config, *, model=None, checkpoint=None)` | 对验证划分运行评估。可传当前内存中的 `E3A`，也可指定一个训练 checkpoint。训练期间的验证复用该评估循环 |
| `test(config, *, model=None, checkpoint=None)` | 对配置指定的测试划分运行评估。使用显式传入的模型或 checkpoint，返回可算指标与预测文件路径。隐藏标签协议返回提交所需的预测 |

`val` 和 `test` 从内存模型与 checkpoint 中二选一，并在评估模式下执行前向。这些入口是普通 Python 函数，可在 IDE、Notebook、REPL 和脚本里直接调用。调用函数时由参数决定配置和阶段，CLI 负责解析命令行参数并调用这些函数。`load_config` 使用 Hydra Compose 的上下文加载 YAML，支持在同一 Python 会话反复加载实验配置。也可以直接构造配置对象，交给模型或 runner。 [Hydra Compose API](https://hydra.cc/docs/1.3/advanced/compose_api/)

未来的 Python 调用方式如下。路径、数据划分和权重由配置提供。

```python
from e3a import E3A
from e3a.config import load_config
from e3a.runner import train, val, test

config = load_config(config_dir="/shares2/gaojia/code/E3A/E3A-S/configs")
config.loader.num_workers = 0

model = E3A(config.model)
result = train(config, model=model)
validation = val(config, model=model)
testing = test(config, checkpoint=result.best_checkpoint)
```

只调试前向时，直接构建 `E3A` 并调用 `model(rgb, frame_timestamps_sec, memory=previous_memory)` 即可。模型包可以独立导入，训练和评估入口负责准备批次、权重和设备。

## 配置与依赖

| 用途 | 选择 |
| --- | --- |
| 实验配置 | **Hydra Core + OmegaConf**。`config.yaml` 管共享默认值，`data/` 管数据版本、划分和采样，`model/` 管结构参数，`experiment/` 只记录实验差异。`loader`、优化器、运行参数最初以根配置的几个小节表达 |
| 数据 | **`torch.utils.data.Dataset`、`DataLoader`、`DistributedSampler`**。保留现有 HOI4D 已核验的 OpenCV 解码路径。采样逻辑放在 `data/windows.py`，避免分散到不同入口 |
| 模型和训练 | **PyTorch `nn.Module`、`torch.optim`、`torch.amp`**。从单卡训练开始，需要多卡时使用 `torchrun` 与 DDP。E3A 的训练循环保留可直接审计的双窗梯度路径 |
| 训练匹配 | 采用 **SciPy `linear_sum_assignment`** 求解，E3A 定义跨窗轨迹匹配代价和缺标规则。VidEoMT 可作为对照来源 |
| 打包和验证 | **`pyproject.toml`、pytest、Ruff**。在验证目标 PyTorch/CUDA 环境后锁定可复现的依赖版本 |

Hydra 只负责组合配置。模型和数据类通过显式构造参数创建。机器专用的数据根和权重路径可通过 Python 配置对象、环境变量或 CLI 提供。`outputs/` 保存每次运行的解析配置、代码与上游版本、评估指标和 checkpoint。几何开关、跨窗记忆和写回开关走同一模型实现，便于做等预算消融。 [Hydra Config Groups](https://hydra.cc/docs/1.3/tutorials/basic/your_first_app/config_groups/) · [PyTorch DataLoader](https://docs.pytorch.org/docs/stable/data.html) · [SciPy 线性分配](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)

## 第三方源码

- `third_party/vggt-omega/` 保存上游源码，导入名用官方的 `vggt_omega`。E3A 的接入代码放在 `models/backbones/vggt_omega.py`。如需在第 14、20 层暴露回调，把接口改动集中在 `patches/vggt-omega/`，并用关闭写回时的输出一致性测试核对原版行为。
- `third_party/vggt-omega/` 随 E3A-S 提供可直接安装的骨干源码和上游许可证。E3A 所需的两个改动记录在 `patches/vggt-omega/`。
- VGGT-Ω 是默认模型使用的第三方骨干。VidEoMT、EntitySAM 和 SAM 系列可用于离线标注或对照实验，相关说明见 [第三方源码](../third_party/README.md)。

## 命名与实施顺序

Python 文件、函数和字段使用 `snake_case`，类使用 `PascalCase`。文件名表达职责，类名表达领域对象。例如 `entity_memory.py` 中定义 `EntityMemory`，`windows.py` 中定义 `sample_observation_windows`。张量名使用 `identity_tokens`、`state_tokens`、`target_entity_ids`、`frame_timestamps_sec`。坐标变换方向写进名称，例如 `camera_from_world`。单位和张量形状写在接口附近，公式里的 `Z` 和 `S` 可留在推导与注释中。

模块编写顺序、每一步的文件和 Python 验收条件见 [代码撰写路线](implementation-roadmap.md)。
