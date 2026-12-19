# Inspecting EPIC action grounding

Use a trained three-source, quality or focus checkpoint. The tool runs locally without optimizer updates. A new checkpoint stores unambiguous VISOR names found during training. Older checkpoints rebuild the names from the VISOR training dataset, so keep the training roots and split available.

```bash
CUDA_VISIBLE_DEVICES=0 E3A_BLOCK_MOMENTS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/inspect_queries.py --diagnose \
  --checkpoint outputs/epic_three_bs4/last.pt \
  --index 0 --epic-samples 32 --seed 42 --grad-samples 0 \
  --output outputs/diagnostics/semantics
```

The ZIP contains sample images. Extract it and open dashboard.html. The single selected example appears in epic/grounding.jpg. Training previews include the same panel in previews/anticipation_latest.jpg. The JSON records contain all non-hand candidates. Each preview also has a stamped JSON for later comparison.

## Reading the panel

- Target is the marginal probability of a slot. Share is the slot's fraction of the top predicted action score. For a fixed verb and noun pair, normalize P(slot) × P(verb given slot) × P(noun given slot) across all candidates, including the scene. These rankings can differ. This decomposition describes model scores and cannot establish a causal effect.
- The highlighted candidate maximizes Share. The displayed frame is the most recent observed frame where its independent mask is active and nonempty. Frame numbering starts at one within the clip. Scene winners and slots without a usable mask get no overlay. Target IDs refer to model slots, with no instance-level verification.
- VISOR class is the class prediction at that frame. Slot noun is the top noun conditional on that candidate. The agreement field compares the mapped VISOR class to the noun of the overall predicted top action. Visibility, mask quality and class scores are independent predictions.
- The VISOR training vocabulary uses a name only when its class ID has a single normalized name. The EPIC mapping requires a unique exact noun key after whitespace and case normalization. Hand labels are excluded. Missing names remain IDs and ambiguous links remain unknown. Numeric class IDs are never assumed interchangeable.

## Reading the subset

The optional --epic-samples probe uses a seeded sample of decodable validation windows. It runs one additional forward pass per sampled window. The selected visualization may or may not be in this subset. Compare checkpoints using the same seed, dataset and reported sample IDs.

summary.json contains epic_probe with raw rows and denominators. scene_first counts scene winners for the selected action, while masked counts winners with a usable mask. different_slots counts disagreements between the two rankings. The two noun agreement rates use mapped cases only. No comparable examples yields null. action_hit5 is a subset hit rate, distinct from benchmark macro recall. Correct noun matches do not verify the particular instance or its mask.

## Optional training objective

anticipation.semantic_weight defaults to zero. The separate three-source schedule does not provide verified action-to-instance links, so leave it off for epic_three, epic_quality and epic_focus. Verified frame alignment alone is insufficient. An enabled experiment requires verified EPIC target links, both classifier heads, unambiguous class mappings and a frame-local matched non-hand instance. The annotated class and the teacher's top mapped class must both agree with the event noun. The detached current class distribution is projected onto EPIC noun indices, summing mapped probabilities and renormalizing. SemKL trains the noun distribution of that slot. Weak links, scene predictions without a verified match, unmapped classes and conflicting evidence receive no such loss. Check future_semantic supervision counts before interpreting an experiment.
