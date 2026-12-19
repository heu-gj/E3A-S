# E3A focused query experiment

This optional configuration extends epic_quality. The original three-source and quality configurations keep their attention and loss defaults. EPIC, EntitySeg and VISOR keep the 2/1/1 batch schedule. No second encoder is loaded.

## Training

Run from the repository root. Pick an existing three-source or quality checkpoint. A warm start uses a fresh optimizer. With a three-source checkpoint, the quality and multiscale layers also need training.

```bash
export E3A_INIT="$PWD/outputs/epic_three_bs4/last.pt"
export E3A_CACHE_DIR=/data2/gaojia/datasets/E3A_CACHE
export E3A_BATCH=4 E3A_WORKERS=3 CUDA_VISIBLE_DEVICES=0,1
bash tools/train_focus.sh training.epochs=1
```

If the destination already has last.pt, the launcher resumes it. Set E3A_OUTPUT to a fresh directory for every new variant. For the default destination, run the following on an available GPU.

```bash
CUDA_VISIBLE_DEVICES=0 E3A_BLOCK_MOMENTS=1 python -u tools/inspect_queries.py \
  --checkpoint outputs/epic_focus_bs4/last.pt --diagnose --grad-samples 4 \
  --output outputs/diagnostics/focus
```

Check attention.jpg for the layer 14 attention, coarse probability, layer 20 attention and final mask of each selected query. The coarse probabilities share one color scale. Attention heatmaps use independent scales.

## Architecture and cost

Layer 14 retains its global read. Its updated normalized queries score the same projected patch features used by attention. The coarse logits exclude the camera and registers. Matched slots receive patch occupancy BCE and Dice weighted by the valid pixel fraction. They reuse the final assignment, including hand reservations. Unannotated frames contribute no coarse mask loss.

Layer 20 adds a detached spatial log bias to the existing geometry bias. One term uses sigmoid masks, the other uses a softmax over objects and a fixed background logit. The two hand slots are excluded from object competition. For each term, a 3 by 3 maximum filter expands support. A probability floor keeps distant patches reachable. Subtracting each map's peak log weight keeps uniform evidence neutral. The read still evaluates all patches. This is a preference for local evidence, with no hard guarantee against duplicate predictions. The detached bias keeps the auxiliary objective responsible for training coarse masks. The ordinary entity and final mask paths remain differentiable.

For 97 verbs, 289 nouns, 305 entity classes, 66 slots and a frozen full-width backbone, the model parameter counts are as follows.

| Experiment | Total | Trainable |
| --- | ---: | ---: |
| epic_three | 1,148,954,437 | 5,140,252 |
| epic_quality | 1,149,654,406 | 5,840,221 |
| epic_focus | 1,149,654,406 | 5,840,221 |

At 8 frames of 432 by 768, the coarse map has 684,288 values per window. The added dot product costs about 175 million multiply-accumulates. This excludes pooling, spatial bias, training loss and saved activations. Measure GPU time and peak memory on the target hardware.

## Ablations

Start all runs from the same weights and keep seed, data windows, optimizer reset, thresholds and budget fixed. Each row lists overrides for tools/train_focus.sh.

| Run | Overrides |
| --- | --- |
| Quality control | model.coarse_masks=false training.loss.coarse_mask=0 model.mask_focus=0 model.query_competition=0 |
| Coarse supervision alone | model.mask_focus=0 model.query_competition=0 |
| Coarse and local attention | model.query_competition=0 |
| Coarse and competition | model.mask_focus=0 |
| Full | none |

Compare duplicate_rate with active_queries_per_labeled_frame, mask_recall75, small_mask_recall75, inner_edge_iou_2px and future_action_top5_macro_recall. Fewer active masks can lower duplicates while missing targets. Inspect before_quality metrics to isolate threshold effects. VISOR labels are sparse. Keep the simplest variant that preserves held-out object recall, boundaries and anticipation across repeated runs.
