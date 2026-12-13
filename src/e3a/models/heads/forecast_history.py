import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _slot_weights(dense: Tensor, masks: Tensor, visibility: Tensor) -> Tensor:
    """Map observed slots onto the final frame's order using mask-pooled VGGT features."""
    # Work at the dense head's native resolution, without expanding pixels across slots.
    spatial = F.interpolate(
        masks.flatten(0, 1), dense.shape[-2:], mode="bilinear", align_corners=False
    ).unflatten(0, masks.shape[:2])
    weights = spatial.float().flatten(-2).softmax(dim=-1)
    pixels = dense.flatten(-2)
    # Remove the frame-wide component shared by almost uniform masks.
    pooled = (weights - 1 / weights.shape[-1]) @ pixels.float().transpose(-1, -2)
    appearance = F.normalize(pooled, dim=-1, eps=1e-5)
    cosine = appearance[:, -1:] @ appearance[:, :-1].transpose(-1, -2)
    reliability = visibility[:, :-1].float().sigmoid().clamp_min(1e-6)
    logits = 10 * cosine + reliability.log().unsqueeze(-2)
    history = logits.softmax(dim=-1)
    slots = visibility.shape[-1]
    anchor = torch.eye(slots, device=history.device, dtype=history.dtype)
    return torch.cat((history, anchor.expand(history.shape[0], 1, -1, -1)), dim=1)


def _pair_features(centers: Tensor, valid: Tensor, timestamps: Tensor) -> Tensor:
    """Directed 3D offsets, distance and closing speed in units of window scale."""
    centers = centers.float().masked_fill(~valid.unsqueeze(-1), 0)
    radii = centers.detach().norm(dim=-1).masked_fill(~valid, torch.nan)
    scale = radii.flatten(1).nanmedian(dim=1).values.nan_to_num(nan=1.0).clamp_min(1e-6)
    points = centers / scale[:, None, None, None]
    delta = points.unsqueeze(-3) - points.unsqueeze(-2)
    distance = delta.norm(dim=-1)
    neighbors = ~torch.eye(valid.shape[-1], device=valid.device, dtype=torch.bool)
    pairs = valid.unsqueeze(-1) & valid.unsqueeze(-2) & neighbors
    elapsed = timestamps.diff(dim=1).float()[..., None, None]
    moving = pairs[:, 1:] & pairs[:, :-1] & (elapsed > 0)
    speed = -distance.diff(dim=1) / elapsed.clamp_min(1e-6)
    speed = F.pad(speed.masked_fill(~moving, 0), (0, 0, 0, 0, 1, 0))
    moving = F.pad(moving, (0, 0, 0, 0, 1, 0))
    scalar = torch.stack((distance.tanh(), speed.tanh(), moving.float()), dim=-1)
    features = torch.cat((delta.tanh(), scalar), dim=-1)
    return features.masked_fill(~pairs[..., None], 0)


class ForecastHistory(nn.Module):
    """Read only observations available at the cutoff, leaving mask predictions untouched."""

    def __init__(self, dim: int, heads: int, layers: int, *, align_slots: bool, motion: bool):
        super().__init__()
        self.align_slots = align_slots
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim,
                heads,
                4 * dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )
        if layers:
            self.query = nn.Parameter(torch.empty(1, 1, dim))
            nn.init.normal_(self.query, std=0.02)
            self.time = nn.Linear(2, dim)
            self.norm = nn.LayerNorm(dim)
        self.motion = nn.Linear(6, dim, bias=False) if motion else None

    def forward(
        self,
        relations: Tensor,
        predictions: dict[str, Tensor],
        dense: Tensor,
        timestamps: Tensor,
        cutoff: Tensor,
        frame_valid: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        visibility = predictions["visibility_logits"]
        association = None
        # Persistent memory already reserves identities, including recycled slots.
        if self.align_slots and frame_valid is None and relations.shape[1] > 1:
            association = _slot_weights(dense, predictions["mask_logits"], visibility)
            relations = association.to(relations) @ relations
            presence = association @ visibility.float().sigmoid().unsqueeze(-1)
            # A diffuse match should contribute less than a distinctive match.
            confidence = association.square().sum(dim=-1)
            aligned = torch.logit(presence.squeeze(-1) * confidence, eps=1e-6)
            visibility = torch.cat((aligned[:, :-1], visibility[:, -1:]), dim=1)

        if self.motion is not None:
            centers = predictions["entity_centers_3d"]
            valid = predictions["entity_center_valid"] & centers.isfinite().all(dim=-1)
            if association is not None:
                weights = association * valid.unsqueeze(-2)
                mass = weights.sum(dim=-1, keepdim=True)
                centers = weights @ centers.masked_fill(~valid[..., None], 0).float()
                centers = centers / mass.clamp_min(1e-6)
                # Do not infer motion from a centroid between several competing objects.
                valid = weights.amax(dim=-1) > 0.5
            if frame_valid is not None:
                valid = valid & frame_valid
            pairs = _pair_features(centers, valid, timestamps)
            # No bias: invalid pairs contribute exactly zero.
            neighbors = visibility.sigmoid().unsqueeze(-2) * valid.unsqueeze(-2)
            neighbors = neighbors * ~torch.eye(
                valid.shape[-1], device=valid.device, dtype=torch.bool
            )
            weights = neighbors / neighbors.sum(dim=-1, keepdim=True).clamp_min(1)
            context = (pairs * weights.unsqueeze(-1)).sum(dim=-2)
            relations = relations + self.motion(context.to(relations))

        if not self.layers:
            return relations, visibility, None

        batch, _, slots, dim = relations.shape
        age = (cutoff[:, None] - timestamps).to(relations)
        timing = torch.stack((age[..., None].expand_as(visibility), visibility.sigmoid()), dim=-1)
        history = relations + self.time(timing.to(relations))
        history = history.transpose(1, 2).flatten(0, 1)
        query = self.query.expand(batch * slots, 1, dim)
        tokens = torch.cat((history, query), dim=1)
        # The forecast query stays valid even for slots lacking any history.
        padding = None
        if frame_valid is not None:
            padding = F.pad(~frame_valid.transpose(1, 2).flatten(0, 1), (0, 1), value=False)
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask=padding)
        context = self.norm(tokens[:, -1]).reshape(batch, slots, dim)
        return relations, visibility, context
