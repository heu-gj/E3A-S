# E3A quality experiment

Run from the repository root in the existing E3A environment. This experiment uses the same three sources and 2/1/1 schedule as epic_three. The existing training entry point keeps its defaults.

```bash
CUDA_VISIBLE_DEVICES=0,1 E3A_BATCH=4 E3A_WORKERS=3 \
E3A_CACHE_DIR=/data2/gaojia/datasets/E3A_CACHE \
E3A_INIT="$PWD/outputs/epic_three_bs4/last.pt" \
bash tools/train_quality.sh training.epochs=1
```

The new run writes to outputs/epic_quality_bs4. E3A_INIT loads compatible model parameters once, with a fresh AdamW optimizer. Omit it to initialize from VGGT-Omega. The new experiment's last.pt takes precedence on resume. To extend the run, raise training.epochs to the desired total. Use a new E3A_OUTPUT for each ablation. To compare fairly, continue a baseline from the same starting weights with the same optimizer reset, seed, budget and evaluation windows.

## Interpreting the experiment

- Matching costs are controlled by training.matching when independent is true. Loss weights are under training.loss. The default quality experiment weights BCE, Dice, boundary, L1 and GIoU by 2, 3, 1, 2 and 1.
- Redundant mask supervision is a heuristic. For unmatched object slots at least 80% contained in the union of matched objects, suppress foreground logits only on that overlap. VISOR does not treat empty slots or unlabeled regions as verified negatives. Setting training.loss.redundant_mask=0 returns to the original EntitySeg-only negative mining policy.
- The quality head predicts IoU on matched masks. Its target is detached. For objects, apply the visibility gate and a minimum visibility times quality score of 0.15. Dedicated hands are exempt from this extra gate. Check before_quality_mask_recall75 and before_quality_small_mask_recall75 alongside the filtered values. Use evaluation.min_mask_score=0 to disable the extra gate. Mask compositing still uses quality when the head exists.
- The learned patch and query residuals start at zero. The quality branch starts untrained. Turn off the residuals with model.multiscale_masks=false. Disable quality with model.mask_quality=false training.loss.mask_quality=0 evaluation.min_mask_score=0.
- Training uses probability to the fourth power for depth-valid mask weights. Center validity still requires at least one supported pixel and sufficient visibility. Inference uses the original threshold. Set model.geometry.soft_mask_training=false to use hard masks throughout.
- Quick validation uses a fixed sample every 500 batches by default. Compare final per-source validation metrics and excluded_decode_windows across runs. Sparse VISOR precision only measures overlap with annotated targets.

## Diagnostics

```bash
CUDA_VISIBLE_DEVICES=0 E3A_BLOCK_MOMENTS=1 python -u tools/inspect_queries.py \
  --checkpoint outputs/epic_quality_bs4/last.pt --source visor \
  --index 0 --fit-steps 1 --component-grads --output outputs/quality_probe
```

Repeat with entity and epic. This fits an isolated training sample in memory and does not change the checkpoint. Inspect weighted_query_grad_l2 in the first JSONL record. It measures gradients on the shared entity query parameters before clipping. Null means disconnected for this sample. Compare multiple samples. The probe performs extra backward passes and is disabled in normal training.

Scene@1 is the fraction of labeled actions where the unlocalized candidate has highest target probability. NoSceneR5 removes only that output candidate and counts windows with no object candidate as misses. PairedR5 and SwapR5 compare the same windows in local batches of at least two, cycling object relation features and their visibility across clips while retaining hands. These are inference sensitivity checks. The relation features already mix information, so they cannot isolate the contribution of 3D geometry. Run matched retraining ablations before making causal claims.
