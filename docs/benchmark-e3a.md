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
