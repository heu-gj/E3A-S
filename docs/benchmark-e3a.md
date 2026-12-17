# E3A single-GPU benchmark

Run from the E3A-S root in the training environment. Set VGGT_OMEGA_CHECKPOINT to
the VGGT-Ω weights. The EPIC_RGB_ROOT, EPIC_ANNOTATIONS and VISOR_ROOT defaults
are the same as epic_entityseg_detail. EntitySeg and HOI4D are optional for this test.

```bash
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_e3a.py --sweep
```

Omit --sweep for just the 8-frame 432×768 detail model. Use --random-init to
measure shapes and costs without pretrained weights. The task heads start from
random weights in both modes. No checkpoint is saved or updated. Each case
uses fresh model and optimizer state. The JSON report is replaced after every
case at outputs/benchmark_e3a.json. Pass --output to retain multiple runs.

All cases use batch size one and the same annotated training action. RGB is
decoded and transferred once before timing. A 16-frame case samples at 4 Hz,
and 8-frame cases at 2 Hz. Object counts exclude the two hand slots. Compare
rows differing in one column to isolate the cost of a design choice.

- VGGTms and E3Ams are synchronized median latencies per window. Standalone VGGT
  includes pose and dense prediction with E3A callbacks disabled. The complete
  E3A model remains resident during both timings. The JSON overhead percentage
  compares mean latencies. Win/s is throughput for independent windows.
- Stage times use a separate instrumented pass. Nested stages are exclusive.
  For example, add mask_head and mask_detail for total segmentation head time.
  The backbone row excludes dense_head, coarse_geometry and both interactions.
  Other includes operations outside the timed submodules such as entity measurement.
- FLOPs use torch.utils.flop_counter, which estimates supported forward operators
  only. Use --no-flops to skip counting.
- StepMs includes the training forward, matching, losses, backward, clipping and
  AdamW update on the reused sample. The detail toggle also controls boundary loss.
  This excludes loader overhead and multi-GPU communication. Use --inference-only
  to skip training. GPU peaks are PyTorch allocated MiB after warm-up, including
  resident weights and, for training, optimizer state. A CUDA OOM is recorded
  and the sweep proceeds to the next case.
- The default repeats are 3 warmups, 20 inference measurements and 3 measured
  training steps. For more stable tails try --runs 100 --train-runs 10.
  These are timing measurements on one sample, not validation scores.

## Compact relation ablation and 3D inspection

The Slim column isolates the optional compact relation head. Keep the same
weights for VGGT-Ω, training schedule, split and seed. Use separate output
directories and start each run from the same backbone, since the two relation
heads have different parameter shapes. Existing checkpoints default to the
original head when the compact flag is absent.

```bash
E3A_EXPERIMENT=epic_entityseg_detail bash tools/train_epic_visor.sh
E3A_EXPERIMENT=epic_entityseg_compact bash tools/train_epic_visor.sh
python tools/compare_relations.py
python tools/view_interactions.py --checkpoint outputs/epic_entityseg_detail/last.pt --index 0
```

The comparison uses the latest shared epoch in metrics.json by default.
It checks update and target counts, not the identity of each sample. Missing
or lower scores return a nonzero status. Compare speed separately and repeat
across seeds before selecting a model.

The viewer writes outputs/interaction.html for one EPIC validation window.
Open a local copy in a browser. It embeds RGB images and predictions, so keep
it private. Use --index for another window or --stride to change point density.
The point cloud is subsampled. Measurements use the full predicted mask support.
All positions are relative to the first camera, divided by the median valid
entity radius over the window. Displayed distances precede tanh. They represent
separations of visible-region centers, not metric surface gaps. Contact is a
separate model prediction. Slot traces can switch identity. The forecast shown
throughout playback belongs to the end of the observation window.

## Full-resolution geometry comparison

```bash
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_e3a.py --compare-geometry --inference-only --no-flops --output outputs/geometry_ab.json
```

Add --random-init to match an untrained timing run. The two passes share a
single model, weights and input. The benchmark measures the optimized forward
first, then temporarily restores the old depth reduction and mask pooling for
a second inference timing. It checks the raw depth median exactly, discrete
outputs exactly, and floating-point geometry and prediction logits at rtol
1e-5 and atol 1e-6. No training update occurs between the passes. If training
is enabled the training timings are for the optimized implementation only.

Compare reference_inference to inference, and reference_original_other_ms to
original_other_ms. The latter two sum the newly separated exclusive intervals
including residual other. Comparing the new residual alone to old logs would
overstate the gain. The legacy mask filtering and area time is included in
measurement_other. The optimized path reports mask_weights_area separately.
Depth median is still computed across every pixel. No geometry grid, mask
resolution or query count changes. Latency depends on the device and Torch
version. This check does not replace validation across the dataset.

## Isolate center and variance pooling on CUDA

```bash
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_e3a.py --random-init --compare-moments --inference-only --no-flops --warmup 5 --runs 30 --output outputs/moments_ab.json
```

This flag enables blocked pooling in the benchmark process and compares it with
the direct matrix products from 0e650c6. Both passes retain the optimized median
and mask filtering. Remove --random-init to use VGGT_OMEGA_CHECKPOINT.
Run without --inference-only for training measurements on the new path.
The per-window mask mass, support, precision and resolution stay the same.
Reordered sums can round differently. Inspect max_absolute_error and
geometry_errors in the report. Any failed comparison exits nonzero after saving
the timings. A single input check does not establish dataset accuracy.

For normal training or inference, blocked pooling is opt-in with
E3A_BLOCK_MOMENTS=1. Leave it unset for the previous implementation.
Only CUDA inputs with at least 16384 pixels divisible by 256 take the blocked
path. All EPIC benchmark sizes meet this requirement. No weight conversion
is needed. Use E3A_BLOCK_MOMENTS=1 with --compare-geometry for the cumulative
comparison against the original implementation before either optimization.
