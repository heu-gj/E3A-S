import math
from copy import deepcopy
from dataclasses import replace

import torch
from torch import Tensor, nn

from ..config import ModelConfig
from ..geometry.alignment import align_windows
from ..geometry.entity_state import (
    background_patches,
    commit_geometry,
    entity_geometry_features,
    fine_patch_points,
    measure_entities,
)
from ..geometry.motion import pair_features
from .backbones import VGGTOmegaBackbone
from .entity_interaction import EntityInteraction, spatial_prior
from .entity_memory import EntityMemory, EntityMemoryUpdate
from .heads import EntityHead
from .heads.action_segmentation import ActionSegmentationHead
from .heads.anticipation import AnticipationHead
from .heads.coarse_geometry import CoarseGeometryHead
from .heads.forecast_history import ForecastHistory
from .heads.relation import CompactRelationHead, EntityRelationHead
from .v2 import WindowDecoder, resolve_instances


class E3A(nn.Module):
    """Run E3A on one observation window."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config = deepcopy(config)
        if config.num_entity_queries < 1:
            raise ValueError("num_entity_queries must be positive.")
        if (
            config.num_hand_queries not in (0, 2)
            or config.num_hand_queries >= config.num_entity_queries
        ):
            raise ValueError("Reserve zero or two hand queries and at least one object query.")
        if (config.instance_competition or config.spatial_penalty) and not config.entity_v2:
            raise ValueError("Instance competition and spatial penalty require V2")
        if config.detail_ownership and not (config.geometry_ownership and config.mask_quality):
            raise ValueError("Detail ownership requires geometry ownership and mask quality")
        if config.geometry_ownership and not (
            config.entity_v2
            and config.instance_competition
            and config.geometry.enabled
            and config.geometry.soft_mask_training
            and not config.spatial_penalty
        ):
            raise ValueError(
                "Geometry ownership requires V2, competition, soft geometry and no late penalty"
            )
        if config.interaction_pointer and not (
            config.entity_v2 and config.forecast_last_query and config.action_labels
        ):
            raise ValueError(
                "Interaction pointer requires V2 with action labels and window readout"
            )
        if not 0 <= config.spatial_penalty <= 4:
            raise ValueError("Spatial penalty must be in [0,4]")
        strengths = (config.mask_focus, config.query_competition)
        if any(not math.isfinite(v) or v < 0 for v in strengths):
            raise ValueError("Mask attention strengths must be finite and nonnegative")
        if any(strengths) and not config.coarse_masks:
            raise ValueError("Mask attention needs model.coarse_masks=true")
        if config.entity_num_classes < 0:
            raise ValueError("entity_num_classes must be nonnegative.")
        if config.entity_pair_bias and not (config.geometry.enabled and config.geometry.use_hints):
            raise ValueError("Entity pair bias requires geometry and geometry hints.")
        if config.forecast_align_slots and (config.num_hand_queries or config.forecast_last_query):
            raise ValueError("Final-frame slot remapping would mix reserved or occluded entities.")
        if config.geometry.use_registered_depth and not config.geometry.enabled:
            raise ValueError("Registered depth supervision requires enabled geometry.")
        self.action_labels = tuple(config.action_labels)
        self.noun_labels = tuple(config.noun_labels)
        self.segmentation_labels = tuple(config.segmentation_labels)
        for labels in (self.action_labels, self.noun_labels, self.segmentation_labels):
            if len(set(labels)) != len(labels) or any(
                not name.strip() or name != name.strip().casefold() for name in labels
            ):
                raise ValueError("Action and noun vocabularies require unique normalized labels.")
        if self.noun_labels and not self.action_labels:
            raise ValueError("Noun prediction requires an anticipation vocabulary.")
        history = (
            config.forecast_layers or config.forecast_align_slots or config.forecast_pair_motion
        )
        if config.forecast_layers < 0 or (history and not self.action_labels):
            raise ValueError("Forecast history requires action labels and nonnegative layer count.")
        if config.forecast_pair_motion and not (
            config.geometry.enabled and config.geometry.use_hints
        ):
            raise ValueError(
                "Forecast pair motion requires geometry.enabled and geometry.use_hints."
            )
        self.anticipation_horizon_sec = config.anticipation_horizon_sec
        if not math.isfinite(self.anticipation_horizon_sec) or self.anticipation_horizon_sec <= 0:
            raise ValueError("anticipation_horizon_sec must be finite and positive.")
        self.backbone = VGGTOmegaBackbone(
            config.backbone_checkpoint,
            autocast=config.backbone_autocast,
            embed_dim=config.backbone_embed_dim,
        )
        self.write_scene_registers = config.write_scene_registers
        self.entity_queries = nn.Parameter(
            torch.empty(config.num_entity_queries, config.entity_dim)
        )
        nn.init.normal_(self.entity_queries, std=0.02)
        self.time_projection = nn.Linear(1, config.entity_dim, bias=False)
        if config.entity_v2:
            if (
                config.num_hand_queries != 2
                or config.memory.enabled
                or config.coarse_masks
                or config.refine_masks
                or (config.mask_quality and not config.detail_ownership)
                or config.multiscale_masks
            ):
                raise ValueError(
                    "V2 requires two hand slots, no persistent memory and no V1 mask heads"
                )
            self.entity_interactions = nn.ModuleDict()
            self.entity_head = WindowDecoder(
                config, self.backbone.pixel_dim, self.backbone.token_dim
            )
        else:
            self.entity_interactions = nn.ModuleDict(
                {
                    str(layer): EntityInteraction(
                        self.backbone.token_dim,
                        config.entity_dim,
                        config.entity_attention_heads,
                        temporal=config.entity_temporal_attention,
                    )
                    for layer in (14, 20)
                }
            )
            self.entity_head = EntityHead(
                config.entity_dim,
                self.backbone.pixel_dim,
                refine=config.refine_masks,
                token_dim=self.backbone.token_dim if config.multiscale_masks else None,
                quality=config.mask_quality,
            )
        self.entity_classifier = (
            nn.Linear(config.entity_dim, config.entity_num_classes)
            if config.entity_num_classes
            else None
        )
        self.geometry_config = config.geometry
        geometry = self.geometry_config
        if geometry.align_windows and not (
            geometry.enabled and geometry.use_hints and config.memory.enabled
        ):
            raise ValueError(
                "Window alignment requires coarse geometry and persistent entity memory."
            )
        if geometry.enabled and not (
            0 <= geometry.min_patch_confidence <= 1
            and 0 < geometry.mask_threshold <= 1
            and 0 <= geometry.visibility_threshold <= 1
            and 0 < geometry.foreground_threshold <= 1
            and 0 <= geometry.attention_strength < math.inf
            and geometry.anchor_frames > 0
            and geometry.anchor_points_per_frame > 0
            and geometry.min_inliers >= 3
            and 0 < geometry.min_inlier_ratio <= 1
            and 0 < geometry.min_static_coverage <= 1
            and 0 < geometry.alignment_tolerance < math.inf
            and 0 <= geometry.coarse_weight < math.inf
            and 0 <= geometry.entity_center_weight < math.inf
            and 0 <= geometry.min_motion_mask_area_ratio <= 1
        ):
            raise ValueError("Invalid geometry thresholds or anchor budget.")
        self.coarse_geometry = (
            CoarseGeometryHead(self.backbone.token_dim) if geometry.enabled else None
        )
        self.segmentation_head = (
            ActionSegmentationHead(
                2 * self.backbone.token_dim,
                config.entity_dim,
                len(self.segmentation_labels),
                use_entities=config.segmentation_use_entities,
            )
            if self.segmentation_labels
            else None
        )
        relation_type = CompactRelationHead if config.compact_relations else EntityRelationHead
        self.relation_head = (
            relation_type(
                config.entity_dim,
                predict_contact=config.predict_contact,
                pair_bias=config.entity_pair_bias,
            )
            if self.action_labels
            or config.predict_contact
            or (self.segmentation_labels and config.segmentation_use_entities)
            else None
        )
        if self.relation_head is not None:
            self.geometry_relation = (
                nn.Linear(8, config.entity_dim, bias=False) if geometry.enabled else None
            )
        if self.action_labels:
            self.anticipation_head = AnticipationHead(
                config.entity_dim,
                len(self.action_labels),
                self.anticipation_horizon_sec,
                len(self.noun_labels),
                readout_heads=config.entity_attention_heads if config.forecast_last_query else 0,
                hand_slots=config.num_hand_queries,
                visibility_threshold=geometry.visibility_threshold,
                interaction_pointer=config.interaction_pointer,
            )
        # Keep all shared parameters initialized identically in memory-on and memory-off runs.
        self.memory_update = (
            EntityMemoryUpdate(self.backbone.token_dim, config.entity_dim, config.memory)
            if config.memory.enabled
            else None
        )
        self.forecast_history = (
            ForecastHistory(
                config.entity_dim,
                config.entity_attention_heads,
                config.forecast_layers,
                align_slots=config.forecast_align_slots,
                motion=config.forecast_pair_motion,
            )
            if history
            else None
        )

    def forward(
        self,
        rgb: Tensor,
        frame_timestamps_sec: Tensor,
        memory: EntityMemory | None = None,
        *,
        forecast_context: Tensor | None = None,
        protocol_cutoff_sec: Tensor | None = None,
        use_memory: bool | None = None,
        view_indices: Tensor | None = None,
        segment_actions: bool = True,
        object_slots_only: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], EntityMemory | None]:
        """Predict scene geometry and entities for one window."""
        if frame_timestamps_sec.ndim != 2 or frame_timestamps_sec.shape != rgb.shape[:2]:
            raise ValueError("frame_timestamps_sec must match the RGB batch and frame dimensions.")
        memory_update = (
            self.memory_update if use_memory is not False and view_indices is None else None
        )
        if (memory is not None or use_memory is True) and memory_update is None:
            raise ValueError("Enable entity memory before passing an episode state.")
        if view_indices is not None:
            times = frame_timestamps_sec
            pattern = torch.arange(times.shape[1], device=view_indices.device) % 2
            if (
                times.shape[1] % 2
                or view_indices.shape != times.shape
                or not (view_indices == pattern).all()
                or not (times[:, ::2] == times[:, 1::2]).all()
            ):
                raise ValueError(
                    "Synchronized input expects alternating ego/exo views at each time."
                )
            frame_times = times[:, ::2]
        else:
            frame_times = frame_timestamps_sec
        increasing = frame_times[:, 1:] > frame_times[:, :-1]
        if not (torch.isfinite(frame_times).all() & increasing.all()):
            raise ValueError("Observation times must be finite and strictly increasing.")
        cutoff = frame_timestamps_sec[:, -1]
        if protocol_cutoff_sec is not None:
            protocol = protocol_cutoff_sec.to(device=cutoff.device)
            if (
                protocol.shape != cutoff.shape
                or not (protocol.isfinite() & (protocol >= cutoff)).all()
            ):
                raise ValueError("Protocol cutoff must be finite and at or after the last frame.")
            cutoff = protocol

        origin = cutoff if self.config.forecast_last_query else frame_timestamps_sec[:, -1]
        relative_time = frame_timestamps_sec - origin[:, None]
        time_embedding = self.time_projection(relative_time.to(self.entity_queries).unsqueeze(-1))
        entities = self.entity_queries + time_embedding.unsqueeze(2)
        timestamps = frame_timestamps_sec.to(device=entities.device)
        patches = None
        coarse = None
        coarse_alignment = None
        geometry = self.geometry_config
        previous = None
        geometry_context = None
        grid = None
        mask_grid = None
        coarse_masks = None
        if (
            self.config.entity_v2
            or geometry.enabled
            or self.config.multiscale_masks
            or self.config.coarse_masks
        ):
            grid = tuple(size // self.backbone.patch_size for size in rgb.shape[-2:])
        if memory_update is not None:
            initial_queries = self.entity_queries.expand(rgb.shape[0], -1, -1)
            if memory is None:
                memory = memory_update.initial(initial_queries, timestamps)
            elif (
                memory.identity.shape != entities[:, 0].shape
                or memory.identity.device != entities.device
                or not (timestamps[:, -1] > memory.cutoff_sec).all()
            ):
                raise ValueError("Episode memory must match the batch and precede the new cutoff.")
            memory = memory_update.prepare(memory, initial_queries, timestamps)
            previous = memory.geometry
            first_novel = timestamps.masked_fill(
                timestamps <= memory.cutoff_sec[:, None], torch.inf
            ).amin(dim=1)
            entities = entities + memory_update.read_tokens(memory, first_novel).unsqueeze(1)
            if previous is not None:
                active = (memory.ids > 0) & (
                    first_novel[:, None] - memory.last_seen_sec
                    <= memory_update.config.lost_after_sec
                )
                geometry_context = replace(
                    previous, coarse_center_valid=previous.coarse_center_valid & active
                )

        def interact(layer: int, tokens: Tensor, patch_token_start: int) -> Tensor:
            nonlocal entities, patches, coarse, coarse_alignment, mask_grid, coarse_masks
            if layer == 11:
                if self.config.entity_v2 or self.config.multiscale_masks:
                    mask_grid = tokens[:, :, patch_token_start:].flatten(0, 1).unflatten(1, grid)
                if memory_update is not None:
                    patches = memory_update.patch_features(tokens[:, :, patch_token_start:])
                if self.coarse_geometry is not None:
                    coarse = self.coarse_geometry(tokens, patch_token_start, grid)
                    if previous is not None and geometry.align_windows:
                        valid = coarse["coarse_valid"] & (
                            coarse["coarse_confidence_logits"].sigmoid()
                            >= geometry.min_patch_confidence
                        )
                        coarse_alignment = align_windows(
                            coarse["coarse_points"],
                            valid,
                            timestamps,
                            previous,
                            geometry,
                            coarse=True,
                        )
            layer_key = str(layer)
            if layer_key in self.entity_interactions:
                cfg = self.config
                prior = None
                if layer == 20 and (cfg.mask_focus or cfg.query_competition):
                    prior = spatial_prior(
                        coarse_masks, cfg.num_hand_queries, cfg.mask_focus, cfg.query_competition
                    )
                result = self.entity_interactions[layer_key](
                    tokens,
                    entities,
                    patch_token_start,
                    write_scene_registers=self.write_scene_registers,
                    geometry=coarse if geometry.use_hints else None,
                    geometry_config=geometry,
                    previous=geometry_context,
                    alignment=coarse_alignment,
                    coarse_grid=grid if layer == 14 and cfg.coarse_masks else None,
                    patch_bias=prior,
                )
                tokens, entities = result[:2]
                if layer == 14 and cfg.coarse_masks:
                    coarse_masks = result[2]
            return tokens

        predictions, _ = self.backbone(rgb, token_interaction=interact, return_dense_features=True)
        dense_features = predictions.pop("dense_features")
        if self.config.entity_v2:
            predictions.update(
                self.entity_head(
                    self.entity_queries,
                    time_embedding,
                    dense_features,
                    mask_grid,
                    rgb.shape[-2:],
                    rgb=rgb,
                    object_slots_only=object_slots_only,
                    geometry=predictions
                    if self.config.spatial_penalty or self.config.geometry_ownership
                    else None,
                )
            )
            entities = predictions["entity_tokens"]
        else:
            predictions["entity_tokens"] = entities
            if coarse_masks is not None:
                predictions["coarse_mask_logits"] = coarse_masks
            predictions.update(
                self.entity_head(
                    entities, dense_features, rgb.shape[-2:], rgb=rgb, patch_grid=mask_grid
                )
            )
        if hands := self.config.num_hand_queries:
            predictions["hand_visible"] = (
                predictions["visibility_logits"][:, :, :hands].sigmoid()
                >= geometry.visibility_threshold
            )
        if self.entity_classifier is not None:
            predictions["entity_class_logits"] = self.entity_classifier(entities)
        if memory_update is not None:
            if patches is None:
                raise RuntimeError("Entity memory requires the VGGT-Ω layer 11 patch features.")
            memory, diagnostics = memory_update.commit(
                memory,
                entities,
                patches,
                predictions["visibility_logits"],
                timestamps,
                initial_queries=initial_queries,
            )
            predictions.update(diagnostics)
        if geometry.enabled:
            if coarse is None:
                raise RuntimeError("Coarse geometry requires VGGT-Ω layer 11 tokens.")
            predictions.update(coarse)
            if self.config.geometry_ownership:
                from .v3 import measure_owned

                measure_owned(predictions, geometry)
            elif self.training and geometry.soft_mask_training:
                measure_entities(predictions, geometry, soft=True)
            else:
                measure_entities(predictions, geometry)
            if memory is not None and geometry.align_windows:
                fine, valid = fine_patch_points(predictions, grid)
                static = background_patches(predictions, grid, geometry.foreground_threshold)
                alignment = (
                    align_windows(
                        fine, valid & static, timestamps, previous, geometry, coarse=False
                    )
                    if previous is not None
                    else None
                )
                predictions["coarse_alignment_valid"] = (
                    coarse_alignment.valid
                    if coarse_alignment is not None
                    else torch.zeros_like(timestamps[:, 0], dtype=torch.bool)
                )
                predictions["fine_alignment_valid"] = (
                    alignment.valid
                    if alignment is not None
                    else torch.zeros_like(predictions["coarse_alignment_valid"])
                )
                predictions["alignment_attempted"] = (
                    (previous.timestamps[:, :, None] == timestamps[:, None, :]).any(dim=(1, 2))
                    if previous is not None and previous.grid == grid
                    else torch.zeros_like(predictions["fine_alignment_valid"])
                )
                if alignment is not None:
                    predictions.update(
                        previous_from_current_scale=alignment.scale,
                        previous_from_current_rotation=alignment.rotation,
                        previous_from_current_translation=alignment.translation,
                    )
                updated_geometry = commit_geometry(
                    predictions, timestamps, fine, valid, geometry, memory.geometry, alignment
                )
                memory = replace(memory, geometry=updated_geometry)
        relations = None
        if self.relation_head is not None:
            relation_entities = entities
            if self.geometry_relation is not None and geometry.use_hints:
                reference_depth = None
                if previous is not None:
                    reference_depth = (
                        previous.fine_anchors.norm(dim=-1).flatten(1).median(dim=1).values
                    )
                features = entity_geometry_features(predictions, reference_depth)
                relation_entities = entities + self.geometry_relation(features.to(entities))
            motion = None
            if self.config.entity_pair_bias and view_indices is None:
                centers = predictions["entity_centers_3d"]
                valid = predictions["entity_center_valid"] & centers.isfinite().all(-1)
                motion = pair_features(centers, valid, timestamps)
            relations, contact = self.relation_head(
                relation_entities,
                predictions["boxes_cxcywh"],
                predictions["visibility_logits"],
                motion=motion,
            )
            predictions["entity_relation_features"] = relations
            if contact is not None:
                predictions["contact_logits"] = contact
        if segment_actions and self.segmentation_head is not None and view_indices is None:
            predictions["action_segmentation_logits"] = self.segmentation_head(
                predictions["camera_and_register_tokens"],
                relations,
                predictions["visibility_logits"],
            )
        if self.action_labels:
            if self.config.entity_v2 and self.noun_labels:
                predictions["object_noun_logits"] = self.anticipation_head.noun(relations)
            predictions["forecast_context"] = relations.mean(dim=(1, 2))
            forecast_features = relations
            target_presence = None
            forecast_frames = None
            if memory is not None:
                forecast_features = relations + memory_update.read_tokens(memory).unsqueeze(1)
                forecast_frames = timestamps[..., None] >= memory.first_seen_sec[:, None]
                target_presence = (
                    memory.presence.masked_fill(diagnostics["entity_lost"], 0)
                    if self.training
                    else (memory.ids > 0) & ~diagnostics["entity_lost"]
                )
            if forecast_context is not None:
                forecast_features = forecast_features + forecast_context[:, None, None]
            visibility = predictions["visibility_logits"]
            if "forecast_support" in predictions:
                vis = visibility.float()
                support = predictions["forecast_support"].float()
                # logit(sigmoid(vis) * support) in a stable form.
                visibility = (
                    vis
                    + support.log()
                    - torch.logaddexp(torch.zeros_like(vis), vis + torch.log1p(-support))
                )
            if self.config.geometry_ownership:
                # Support is a soft prior. Only the final resolved masks decide eligibility.
                target_presence = visibility.sigmoid().amax(1)
            temporal_context = None
            if self.forecast_history is not None and view_indices is None:
                forecast_features, visibility, temporal_context = self.forecast_history(
                    forecast_features,
                    predictions,
                    dense_features,
                    timestamps,
                    cutoff.to(device=timestamps.device),
                    forecast_frames,
                )
            predictions.update(
                self.anticipation_head(
                    forecast_features,
                    visibility,
                    target_presence,
                    frame_valid=forecast_frames,
                    temporal_context=temporal_context,
                )
            )
        if self.config.geometry_ownership and not self.training:
            # Only the final output is discretized. Never re-pool resolved masks for forecasting.
            raw, vis = predictions["mask_logits"], predictions["visibility_logits"]
            score = predictions.get("instance_score_logits", vis)
            masks, selected = resolve_instances(
                raw,
                score,
                geometry.visibility_threshold,
                ownership=not self.config.detail_ownership,
                pixel_only=self.config.detail_ownership,
            )
            kept = selected.sigmoid() >= geometry.visibility_threshold
            visible = vis.masked_fill(~kept, -20.0)
            if self.config.detail_ownership:
                predictions["raw_instance_score_logits"] = score
                predictions["instance_score_logits"] = selected
            predictions.update(
                raw_mask_logits=raw,
                raw_visibility_logits=vis,
                mask_logits=masks,
                visibility_logits=visible,
            )
            predictions["hand_visible"] = kept[..., :2]
            predictions["entity_center_valid"] = predictions["entity_center_valid"] & kept
            if "future_target_logits" in predictions:
                target = predictions["future_target_logits"]
                predictions["future_target_logits"] = torch.cat(
                    (target[:, :-1].masked_fill(~kept.any(1), -torch.inf), target[:, -1:]), dim=1
                )
        return predictions, memory
