# E3A-S

Entity-grounded 3D action anticipation. E3A predicts scene geometry and per-frame entities in one forward, with optional persistent identity and future action heads. For the local HOI4D, VISOR, EPIC-100 and Ego-Exo4D workflows, see the [implementation roadmap](docs/implementation-roadmap.md) and [dataset experiments](docs/dataset-experiments.md).

For 2 hand and 32 object queries with temporal attention and last-frame readout, see [the unified EPIC experiment](docs/unified-epic.md). The preset reads original MP4s or full-rate JPEGs. For two GPUs and required VISOR masks, follow the [EPIC + VISOR setup](docs/unified-epic.md#epic--visor-双卡训练) and run `bash tools/train_epic_visor.sh training.epochs=5`.

Activate the `e3a` Conda environment and run `python -m pip install -e .` from the checkout. You can then read a real batch from a Python session or notebook using the same interpreter.

```python
from pathlib import Path

from e3a.config import load_config
from e3a.data import build_dataloader

config = load_config(
    "/shares2/gaojia/code/E3A/E3A-S/configs",
    overrides=["experiment=hoi4d_smoke"],
)
config.data.root = Path("/shares2/gaojia/datasets/M3T/HOI4D")

loader = build_dataloader(config, split="train")
sample = loader.dataset[0]
batch = next(iter(loader))
```

Edit `configs/data/hoi4d.yaml` for observation windows and dataset splits, or `configs/config.yaml` for DataLoader settings. Experiment presets in `configs/experiment/` override the shared configuration. Python assignments and `load_config(..., overrides=[...])` support interactive changes.

`HOI4DDataset` is also available from `e3a.data` for direct use. The data root can point to the HOI4D directory or its `extracted/` directory. Assign source sequence IDs to `config.data.sequences` before constructing a split. Sets for training, validation and testing should be disjoint.

Each batch contains `rgb` of shape `[B,T,3,H,W]` in `[0,1]`, source `frame_indices`, `frame_timestamps_sec`, `cutoff_sec` and `sequence_id`. Timestamps use source frame indices and the video FPS. The `annotations` mapping contains motion-mask maps, their validity, camera intrinsics and one variable-length action record per sample. A missing mask has `mask_available=False` and an all-false `pixel_valid` map. An unknown color also has `pixel_valid=False`. Instance IDs are local HOI4D part groups.

Set `config.data.include_depth = True` to read `depth_raw` and `depth_valid`. Depth retains source numeric values. Intrinsics are resized to match RGB. Physical units and RGB-D registration require a separate evaluation protocol.

## Run the E3A forward

From the E3A-S checkout in the `e3a` Conda environment, run `python -m pip install -e . -e third_party/vggt-omega` so Python imports VGGT-Ω from this checkout. For an IDE session, add `src/` and `third_party/vggt-omega/` to the Python import path of the run configuration.

Set `VGGT_OMEGA_CHECKPOINT` or `config.model.backbone_checkpoint` to the official checkpoint file to use pretrained weights. For a short CPU run, set `config.data.frames_per_window = 2` and `config.data.image_size = [64, 112]` before creating the DataLoader. Use height and width divisible by the VGGT-Ω patch size (16).

```python
import torch

from e3a import E3A

batch = next(iter(build_dataloader(config)))
model = E3A(config.model).eval()
with torch.inference_mode():
    predictions, memory = model(batch["rgb"], batch["frame_timestamps_sec"])

print(predictions["depth"].shape, predictions["mask_logits"].shape)
```

The forward also returns `entity_tokens` `[B,T,K,D]`, `visibility_logits` `[B,T,K]`, `boxes_cxcywh` `[B,T,K,4]` and `mask_logits` `[B,T,K,H,W]`. Boxes are normalized to the image dimensions. Masks align with the input RGB and annotation grid. With memory disabled the second return value is `None`.

Set `model.write_scene_registers = False` to keep entity predictions and compare geometry with the original VGGT-Ω forward. For inspection, `model.backbone(rgb, return_features=True, return_dense_features=True)` exposes cached tokens and the native quarter-resolution dense features.

The local VGGT-Ω source has two patches applied. Reapply them in order when starting from a fresh copy of the same upstream source:

```sh
patch -p1 -d third_party/vggt-omega < patches/vggt-omega/01-token-interaction.patch
patch -p1 -d third_party/vggt-omega < patches/vggt-omega/02-dense-features.patch
```

## Train, validate and test in Python

Training with `device=auto` requires a visible CUDA GPU. The runner checks CUDA before loading the datasets or model.

Set `HOI4D_ROOT` and `VGGT_OMEGA_CHECKPOINT` before loading the config, or assign `config.data.root` and `config.model.backbone_checkpoint` in Python. The smoke preset uses three separate source recordings and limits each phase to one batch. Set your data splits, run directory and batch limits for an experiment.

```python
from e3a.config import load_config
from e3a.runner import test, train, val

config = load_config("configs", overrides=["experiment=hoi4d_training_smoke"])
result = train(config)
selected = result.best_checkpoint or result.last_checkpoint
validation = val(config, checkpoint=selected)
testing = test(config, checkpoint=selected)

config.training.epochs += 1
resumed = train(config, resume_from=result.last_checkpoint)
```

You can pass an in-memory model as `model=` to any of the three entry points. Training saves `last.pt`, `best.pt` when validation recall is available, resolved `config.yaml`, and `metrics.json` under `output_dir`. Resume continues at the next epoch with the saved optimizer state. Validation reports visible-target Mask and Box recall at the configured IoU and visibility thresholds. HOI4D motion masks describe annotated entities with partial coverage, so scores report recall on annotated targets. The loss uses only known pixels and supervised observations. Missing labels leave visibility negatives unsupervised.

`test()` also writes `test_predictions.jsonl` with sequence and window timestamps, local slot indices, visibility scores, normalized boxes, and binary masks as uncompressed column-major RLE. Recall is `None` when the evaluation split has no visible ground-truth instances.

The CLI calls the same Python functions:

```sh
python tools/run.py train experiment=hoi4d_training_smoke
python tools/run.py val --checkpoint outputs/hoi4d_training_smoke/best.pt experiment=hoi4d_training_smoke
python tools/run.py test --checkpoint outputs/hoi4d_training_smoke/best.pt experiment=hoi4d_training_smoke
```

## Train and evaluate future interactions

For EPIC-100, [the experiment guide](docs/dataset-experiments.md#基于-vggt-ω-的时序动作预判) covers the optional mask-based slot alignment, 3D pair motion, and temporal forecast query. Use `experiment=epic_visor_temporal` on existing sparse VISOR data or `experiment=epic_rgb_anticipation` on extracted EPIC frames. Both configurations keep the original verb, noun and joint action metrics.

Use `experiment=hoi4d_anticipation_smoke` to enable the relation and forecast heads through the same `train`, `val`, and `test` functions. The runner builds the verb vocabulary from the training recordings when `model.action_labels` is empty and stores the vocabulary, horizon and exclusions in the checkpoint. To construct `E3A` yourself before training, assign `config.model.action_labels = training_action_labels(config)` using `e3a.data.anticipation.training_action_labels`.

The HOI4D protocol predicts the first eligible action onset strictly after the observation cutoff and within `model.anticipation_horizon_sec`. The prediction time is in seconds from the cutoff to the annotated action start. The default excludes `rest` and `stop`. Windows without a future event need full annotation coverage to contribute a negative event label. Unknown verbs still contribute event and timing supervision. The event, verb, target and onset losses have separate weights under `anticipation`.

HOI4D action annotations supply event and time supervision. To supervise the physical target, set `data.target_annotations` to a JSONL file with independently verified links. Each line contains `sequence_id`, `event_start_sec` copied from the source annotation, `verb` and `target_instance_id` from the sequence's motion-mask instance map. Target matching uses the full final observation window, including overlapping frames. With memory enabled, the match must belong to the entity ID at the forecast cutoff. An unlinked or unresolvable target leaves the target loss unsupervised. `val` and `test` report separate counts for event, verb, onset, target and joint target/verb scoring. `test_predictions.jsonl` includes the forecast at the window cutoff and uses a null slot for an unlocalized prediction.

## Train and inspect persistent identities

Load `experiment=hoi4d_memory_smoke` to train and evaluate ordered, overlapping window pairs from the same recording. Activate it with `model.memory.enabled=true` in other experiments. During training the first window's state flows into the second window before one backward pass. Known instance-to-slot assignments are reserved for the pair, including temporarily absent tracks. Identity supervision compares descriptors pooled from the observation features of different windows. Patch assignment uses known labels and leaves unlabeled pixels unsupervised.

For a manual forward check with a memory-enabled `model` already constructed or trained:

```python
first, second = next(iter(build_dataloader(config, split="val")))
model.eval()
device = next(model.parameters()).device
with torch.inference_mode():
    first_predictions, memory = model(first["rgb"].to(device), first["frame_timestamps_sec"])
    second_predictions, memory = model(second["rgb"].to(device), second["frame_timestamps_sec"], memory)
```

Pass `memory=None` to start a new episode. Within an episode, keep the same batch order and advance each observation cutoff. `entity_ids` contains the active slot IDs at the cutoff, and `entity_frame_ids` records the IDs at each new frame. Zero means there is no confirmed ID. `new_observation_frames` identifies the frames processed by the memory. An unobserved slot can recover its identity before retirement. When a retired slot is reused, the new entity receives a fresh episode-local ID. The `test()` export includes `episode_start_sec`, the per-frame entity ID, and the forecast target ID at the cutoff when grounded. Validation reports identity continuation from first-window bindings and counts saturated episodes. Physical identity accuracy on ambiguous or occluded objects requires independently verified tracks.

## Train and inspect entity geometry

Load `experiment=hoi4d_geometry_smoke` to run the two-window geometry path. `model.geometry.enabled=true` adds a layer-11 head for relative depth, camera and patch reliability. At layers 14 and 20, source patches with reliable geometry receive bounded spatial attention biases. The original camera and dense heads still run in the same forward. Geometry training uses late-head predictions as detached supervision. For data with verified RGB-D registration, `model.geometry.use_registered_depth=true` and `data.include_depth=true` also enable scale-relative sensor depth and matched entity center supervision.

`entity_centers_3d`, `entity_center_valid` and `entity_center_variance` describe the visible surface in the first camera's coordinates for each window. With `model.geometry.align_windows=true`, a fixed number of probable background points from overlapping RGB frames anchor a robust Sim(3) fit. Coarse and dense fits are checked separately against held-out correspondences. A valid coarse fit enables the cross-window attention bias. Displacement and velocity require a valid dense fit and comparable depth-supported mask areas across observations. The ratio of the smaller area to the larger must reach `model.geometry.min_motion_mask_area_ratio` (default `0.8`). This filters large changes in visible support. The exported reference geometry follows consecutive successful alignments. When a dense fit fails, the new window starts a new reference while the identity memory continues. `geometry_reference_start_sec` identifies the active reference. Depth and displacement have model-relative scale.
