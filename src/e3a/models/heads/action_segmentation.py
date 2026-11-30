from torch import Tensor, nn


class ActionSegmentationHead(nn.Module):
    """Decode actions at each observed time from scene and entity features."""

    def __init__(
        self, scene_dim: int, entity_dim: int, num_classes: int, *, use_entities: bool
    ) -> None:
        super().__init__()
        self.scene = nn.Sequential(nn.LayerNorm(scene_dim), nn.Linear(scene_dim, entity_dim))
        self.temporal = nn.Sequential(
            nn.Conv1d(entity_dim, entity_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(entity_dim, entity_dim, kernel_size=3, dilation=2, padding=2),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(entity_dim), nn.Linear(entity_dim, num_classes)
        )
        self.entity = nn.Linear(entity_dim, entity_dim, bias=False) if use_entities else None

    def forward(self, scene_tokens: Tensor, relations: Tensor | None, visibility: Tensor) -> Tensor:
        features = self.scene(scene_tokens.mean(dim=-2).to(self.scene[1].weight.dtype))
        if self.entity is not None and relations is not None:
            weights = visibility.sigmoid()
            entities = (relations * weights[..., None]).sum(dim=-2)
            features = features + self.entity(
                entities / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            )
        temporal = self.temporal(features.transpose(1, 2)).transpose(1, 2)
        return self.classifier(features + temporal)
