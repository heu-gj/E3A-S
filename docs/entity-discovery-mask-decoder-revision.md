# Entity Discovery and Mask Decoder Revision

This revision adds a spatial proposal path and makes mask decoding and persistent
patch assignment share the same entity/background logits.

## Forward path

1. VGGT-Ω produces the dense feature map used by the existing Entity Head.
2. A class-agnostic proposal-score map is predicted on that feature grid.
   Local maxima are selected and their projected features are added to the
   learned Entity Queries. The number of slots remains fixed by
   `model.num_entity_queries`; this is spatially guided slot initialization,
   not unbounded object creation.
3. Spatial seeds are added only to vacant persistent-memory slots. Existing
   identity-bearing slots are left intact. Synchronized ego/exo windows skip
   per-view spatial seeding so both views retain the same learned query slots.
4. Each Entity Query is matched against dense pixel features. A learned
   background logit is appended and the K+1 logits are normalized together.
   Foreground masks therefore compete for each pixel instead of being
   independently thresholded sigmoid maps.
5. Shared assignment logits are refined at half and full image resolution
   using RGB-guided residual convolution blocks.
6. When episode memory is enabled, the coarse assignment logits are resized
   to the VGGT patch grid. Memory adds current appearance and historical
   identity evidence to these same logits before patch ownership and identity
   updates. It no longer starts from a separate foreground/background
   assignment branch.

## Supervision

- `proposal_bce` supervises one center proposal per annotated instance
  with separately averaged positive-center and known-negative terms. Other
  cells inside annotated foreground regions are negatives for the
  center-heatmap objective.
- Unknown pixels are never treated as background.
- Background proposal negatives are used only when the frame explicitly marks
  background as annotated and the downsampled cell is fully known.
- Existing Hungarian matching, mask BCE/Dice, box, visibility, and identity
  losses remain in place.

## Evaluation

The evaluator now reports:

- `mask_miou`: mean IoU over matched detections that pass the configured IoU
  threshold.
- `mask_dice`: Dice over those same matched detections.
- `boundary_f`: one-pixel-tolerance boundary F-score over those same matches.
- `mask_quality_matches`: number of matches contributing to the quality
  metrics.
- `mask_precision` and `mask_f1`: detection precision and F1 using all
  predicted visible slots and annotated visible targets.
- `duplicate_predictions` and `mask_duplicate_rate`: unmatched predictions
  that still overlap an annotated target above the configured IoU threshold.

The matched-mask quality metrics are conditional on the IoU threshold, not AP.
`mask_recall` penalizes missed visible targets, while precision counts false
positive slots. Duplicate counts isolate redundant predictions that overlap a
target already assigned to another slot.

## Checkpoint compatibility

New checkpoints carry `model_revision=2`. Revision-1 checkpoints can still be
loaded for evaluation, but the new proposal and refinement modules are
randomly initialized; the loader emits a warning. Revision-1 optimizer state
cannot be resumed because the model gained trainable parameters and a new
proposal loss. Fine-tune before treating legacy-checkpoint mask metrics as
meaningful.

## Important limitations

- The slot capacity is still fixed at K; the proposal path does not provide
  unlimited dynamic slots.
- Top-k local maxima can still select multiple seeds from one large object or
  miss tightly adjacent small objects.
- Boundary F is a diagnostic metric and does not replace dataset-specific
  instance-mask AP.
- The architecture change requires controlled ablations against the previous
  Entity Head. No performance gain is claimed until those experiments run.
