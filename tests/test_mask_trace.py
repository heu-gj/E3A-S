from types import SimpleNamespace

import cv2
import pytest
import torch

from e3a.mask_trace import trace_frame
from e3a.models.v2 import resolve_instances


@pytest.mark.parametrize("case", ["gate", "duplicate", "ownership", "hand"])
def test_trace(tmp_path, case):
    x = torch.full((1, 1, 4, 16, 16), -2.0)
    x[0, 0, 2, :, :10] = 2
    s = torch.tensor([[[-4.0, -4.0, 1.0, 2.0]]])
    if case == "gate":
        s[0, 0, 2] = -0.2
    elif case == "hand":
        s[0, 0, 0] = 2
        x[0, 0, 0, :, :9] = 1
    else:
        x[0, 0, 3, :, : 9 if case == "duplicate" else 4] = 3
    final, scores = resolve_instances(x, s, pixel_only=True)
    batch = {
        "rgb": torch.zeros((1, 1, 3, 16, 16)),
        "annotations": {"instance_map": (x[:, :, 2] > 0).long() * 39},
    }
    out = {
        "raw_mask_logits": x,
        "raw_visibility_logits": s,
        "raw_instance_score_logits": s,
        "visibility_logits": s,
        "mask_quality_logits": s,
        "instance_score_logits": scores,
        "mask_logits": final,
    }
    cfg = SimpleNamespace(mask_threshold=0.5, visibility_threshold=0.5, min_mask_score=0.0)
    result = trace_frame(batch, out, 0, cfg, 0.5, tmp_path, 39)
    assert result["raw_q"] == 2 and result["iou"]["Raw"] == 1
    assert cv2.imread(str(tmp_path / "trace.png")).shape[:2] == (468, 1536)
    if case == "gate":
        assert result["iou"]["Score gate"] == 0
        assert result["probes"]["gate=0.35,obj_nms=True"]["same_q"] == 1
    elif case == "duplicate":
        assert result["duplicate_blockers"] == [3]
        assert result["iou"]["Duplicate filter"] == 0
    elif case == "hand":
        assert result["iou"]["Before ownership"] == 0
    else:
        assert result["lost_gt_pixels_by_query"] == {3: 64}
        assert result["iou"]["Final"] == pytest.approx(0.6)
