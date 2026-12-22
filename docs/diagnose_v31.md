# V3.1 offline diagnostics

Use the training environment with the editable package installed. This runs one process on one device. It does not update model weights, training logs or optimizer state.

```bash
ckpt=outputs/epic_v31_1024_bs2_subset/last.pt
retry=/data2/gaojia/datasets/E3A_CACHE/epic_frames/epic_v31_95_retry.json
CUDA_VISIBLE_DEVICES=0 python -u tools/diagnose_all.py --checkpoint "$ckpt" \
    --subset-report "$retry" --limit 3 --visuals 1 --epic-samples 3 \
    --grad-samples 1 --output outputs/v31_smoke.zip

CUDA_VISIBLE_DEVICES=0 python -u tools/diagnose_all.py --checkpoint "$ckpt" \
    --subset-report "$retry" --visuals 4 --epic-samples 256 \
    --grad-samples 4 --output outputs/v31_diagnostics.zip
```

Use the same retry report and JPEG root as training. The option sets strict JPEG reads and uses the report's parent as the frame root. For other layouts use the environment variables documented in epic_frames.md. Select segmentation alone with `--sources entity visor`. The default covers all eligible validation windows for segmentation and a seeded sample for EPIC. Use `--limit N` to cap each segmentation dataset. Decode errors and empty segmentation windows are skipped. The archive records evaluated indices. Use distinct output names for different runs. Archives include RGB when visuals are enabled.

Gradients default to off. With optional gradient or reference probes the tool also writes a separate .inference.zip before running them. Pass `--reference-backbone PATH` for original VGGT-Omega weights in the format supported by the backbone constructor. This swaps only the backbone and repeats the same visual probes with the trained heads. Pass `--compare-checkpoint PATH` for relative parameter drift against an earlier E3A state with matching names and shapes. Drift measures cumulative change between checkpoints, not an optimizer step.

## Reading summary.json

- **stages** uses visible annotated targets. Oracle takes the best independent raw slot per target, so a slot can count twice. Subsequent stages use frame-local one-to-one assignments with R75 priority for mIoU and an independent R50 assignment. Size groups are at most 1%, above 1% through 10%, and above 10% of valid pixels. The final stage is the resolved output of V3.1 with default thresholds. transitions75 counts lost and gained target hits separately. Precision uses all nonempty predictions against annotations. Unlabeled VISOR objects can depress it.
- **gate_only** changes only the object threshold score before suppression, keeping hand gates. GT-based scores are diagnostic only. **gt_stride** uses area reduction and bilinear reconstruction of each GT followed by threshold 0.5. This estimates sampling sensitivity, not a formal bound on learned logits.
- **slots** averages raw per-frame measurements. assigned_hits50 uses the R75-priority matching, not the training matcher. Purity and coverage are independent maxima over annotated instances. multi_gt counts slots covering at least half of two or more instances. Fragmentation measures 8-connected components only in visualized windows. Occlusion and invalid pixels can split masks.
- **calibration** compares ordinary slots to their best annotated IoU, including empty slots. ECE and AUC use IoU >= 0.5 as the event. Score plots use log counts with IoU on the vertical axis. A point above the horizontal line and left of the vertical line has high IoU but low score.
- **visuals** shows the last labeled frame or final EPIC observation. PCA is independently fitted for each layer. Compare structure rather than RGB hues. GT point heatmaps and per-frame attention maps are individually contrast-scaled. Frame mass gives absolute attention share. Separation uses distinct same-instance pixel pairs and equally weighted instance pairs at display resolution. Inspect the surviving instance count. NPZ matrices follow slot order and include inactive slots.
- **ablation** reports sample Top-1/5 accuracy and paired changes, not benchmark class-averaged recall. The baseline must replay the unmodified prediction. Interventions operate at the forecast head after relation encoding. Reverse and last change only the readout, leaving contextualized inputs and original window eligibility. Swap uses the preceding compatible sampled window as donor. No pointer removes the interaction pointer contribution. These probes do not establish causality or replace retraining ablations.
- **gradients** uses isolated train windows with checkpoint loss settings. Each weighted term is differentiated at the learned queries. Module norms use total gradients before clipping. Missing gradients are separate from zeros. Conflict cosines use aligned, strided coordinates (up to 4096 per tensor, weighted by stride) and exclude zero-norm pairs. Look for repeated trends over several windows.
