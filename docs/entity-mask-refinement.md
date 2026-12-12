# Entity Mask Refinement

This change adds an RGB-guided refinement stage to the existing query-to-pixel entity mask decoder.

## Forward path

1. Entity queries are projected and matched against VGGT-Omega fused dense features to produce coarse mask logits at the dense feature resolution.
2. A shared RGB stem extracts half-resolution local appearance features once per frame.
3. Each coarse entity mask is resized to half resolution and concatenated with the shared RGB features.
4. A shared lightweight convolutional refiner predicts a residual mask update.
5. Refined logits are resized to the requested image resolution.

The final refinement projection is zero-initialized. This makes the initial refinement residual exactly zero and avoids injecting arbitrary boundary changes at initialization. The legacy call signature remains supported by leaving the optional RGB input unset.

## Scope and non-claims

This is a mask-decoder improvement, not a complete Entity Discovery solution. It does not yet unify the independent memory patch-assignment logits with the mask logits, introduce a new-entity proposal mechanism, or guarantee instance-level mask quality. Those changes require separate ablations because they affect persistent identity assignment and training semantics.

## Validation

`tests/test_entity_mask_head.py` checks output shapes, finite values, gradient flow through the mask path, the legacy RGB-optional path, and invalid RGB shape rejection.

Run `pytest` and `ruff check src tests`.

A dataset-backed training run and mask-quality comparison are still required before treating this change as a demonstrated accuracy improvement.
