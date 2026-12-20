# E3A V3

V3 keeps the V2.2 VGGT tail, four decoder layers, and mask vocabulary. Slots 0 and 1
remain left and right hands. Slots 2 through 65 represent objects. Target index 66
means unlocalized and never owns pixels. The background in the pixel softmax is
separate from the unlocalized target.

## Interaction query

A window readout summarizes each slot's history. A single linear projection of
the scene and the two separately weighted hand summaries makes a dynamic query.
Its dot products with normalized candidate states add to the existing target
scores. The hands condition selection but cannot be selected. The chosen object
can be absent in the final frame. Use its last visible mask in the observed
window. An unlocalized target has no mask.

The query has no independent segmentation output. Selection is over the same
object IDs used for action marginalization. The most probable target can differ
from the largest contributor to a specific verb and noun pair.

## Geometry and supervision

A zero-initialized projection embeds first-camera XYZ normalized by the median
valid radius over the window. Coordinates are relative. Invalid rays contribute
zero. This replaces the late peak penalty. The visibility pass estimates an
initial state, then mask logits plus log visibility compete against a fixed zero
background logit. Appearance pooling uses soft ownership and geometry uses its
square at decoder resolution. Small-object center coverage needs validation.
The ownership loss uses uniquely labeled foreground pixels, excluding hand
competitors for generic EntitySeg person regions. Inference still filters
duplicates and reserves hand pixels after the soft forward pass.

## Run and compare

Use a complete V2.2 checkpoint. Both new projections start at zero, but changing
the pooling and geometry changes predictions even before training. Warm start
resets the optimizer. An existing last.pt in the output folder triggers resume.

```bash
export E3A_INIT=outputs/epic_v22_bs4/last.pt
export E3A_BATCH=2 E3A_WORKERS=3 CUDA_VISIBLE_DEVICES=0,1
E3A_OUTPUT=outputs/v3_full bash tools/train_v3.sh
E3A_OUTPUT=outputs/v3_no_pointer bash tools/train_v3.sh model.interaction_pointer=false
E3A_OUTPUT=outputs/v3_pointer_only bash tools/train_v3.sh model.geometry_ownership=false model.spatial_penalty=1.0
E3A_OUTPUT=outputs/v22_control bash tools/train_v22.sh
```

Run separately with identical initialization, sampling, and optimization budgets.
Use E3A_VERIFIED_FRAMES and E3A_TARGETS together for direct target supervision.
Without verified links, EPIC actions train the pointer indirectly. Compare
matched mask IoU, duplicate and fragment counts, target accuracy on verified
multi-candidate samples, unlocalized rate, action recall and peak GPU memory.
Do not infer target accuracy from action accuracy.
