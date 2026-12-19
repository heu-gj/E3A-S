"""Offline probes for a single E3A checkpoint. No optimizer or training workers."""

import json
import math
import random
import zipfile
from contextlib import ExitStack
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .action_grounding import grounding
from .artifacts import atomic_output
from .data.collate import collate_windows
from .data.loader import build_dataset
from .data.video import Letterbox
from .evaluation.anticipation import decode_forecasts
from .evaluation.mask_scores import mask_scores
from .experiments import anticipation_targets
from .models.episode import forward_window
from .preview import _overlay, action_preview
from .query_preview import query_preview
from .semantics import epic_names, noun_links, training_names
from .training.backbone import configure_backbone_mode
from .training.loop import _batch_losses, loss_weights
from .training.sources import TrainingSource

LAYERS = (5, 11, 14, 20, 23)
PAIRS = ("entity", "visor", "epic")


def _capture(model, batch, device):
    """Rerun attention only for observation; the model still uses its own fast path."""
    features = {}
    attention = {}
    agg = model.backbone.model.aggregator
    start = agg.patch_token_start
    h, w = (d // model.backbone.patch_size for d in batch["rgb"].shape[-2:])

    def tap(module, args, kwargs):
        interact = kwargs["token_interaction"]

        def trace(layer, tokens, offset):
            result = interact(layer, tokens, offset)
            if layer in LAYERS:
                features[f"VGGT {layer}"] = result[0, -1, offset:].reshape(h, w, -1).float().cpu()
            return result

        return args, {**kwargs, "token_interaction": trace}

    def read(layer, module, args, kwargs):
        # Calling forward directly bypasses this pre-hook. Bias includes geometry
        # and register tokens; remove register columns only AFTER softmax.
        _, weights = module.forward(
            *args, **{**kwargs, "need_weights": True, "average_attn_weights": False}
        )
        attention[layer] = (
            weights.float().mean(1)[:, :, start - 1 :].reshape(len(weights), -1, h, w).cpu()
        )

    def spatial(name, value):
        x = value[-1:].float()
        if max(x.shape[-2:]) > 144:
            x = F.interpolate(
                x,
                size=tuple(max(1, round(144 * d / max(x.shape[-2:]))) for d in x.shape[-2:]),
                mode="area",
            )
        features[name] = x[0].permute(1, 2, 0).cpu()

    def projection(module, args, out):
        spatial("Dense", args[0])
        spatial("Projection", out)

    def detail(module, args, out):
        spatial("Fusion", args[1])

    with ExitStack() as stack:
        stack.enter_context(agg.register_forward_pre_hook(tap, with_kwargs=True))
        for key, layer in model.entity_interactions.items():
            stack.enter_context(
                layer.read_attention.register_forward_pre_hook(
                    partial(read, int(key)), with_kwargs=True
                )
            )
        head = model.entity_head
        stack.enter_context(head.pixel_projection.register_forward_hook(projection))
        if head.detail is not None:
            if head.patch_decoder is not None:
                stack.enter_context(head.detail.register_forward_hook(detail))
            stack.enter_context(
                head.detail.fuse.register_forward_hook(lambda m, a, o: spatial("Detail", o))
            )
        out, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
    return out, features, attention


def _save(path, rgb):
    if not cv2.imwrite(
        str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 91]
    ):
        raise OSError(f"Cannot save {path}")


def _unit(x):
    lo, hi = np.percentile(x, [2, 98], axis=(0, 1), keepdims=True)
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-8), 0, 1)


def _heat(data):
    return cv2.applyColorMap(np.uint8(_unit(data) * 255), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]


def _cell(image, title, width=320, height=182):
    out = np.full((height + 28, width, 3), (19, 27, 40), np.uint8)
    out[27:-1, 2:-2] = Letterbox(image.shape[:2], (height, width - 4)).transform(image)
    cv2.putText(
        out, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (221, 238, 245), 1, cv2.LINE_AA
    )
    return out


def _features(path, rgb, features):
    h, w = rgb.shape[:2]
    marked = rgb.copy()
    cv2.drawMarker(marked, (w // 2, h // 2), (255, 202, 37), cv2.MARKER_CROSS, 22, 2)
    rows = []
    summary = {}
    for name, x in features.items():
        flat = x.reshape(-1, x.shape[-1])
        center = x[x.shape[0] // 2, x.shape[1] // 2]
        sim = F.cosine_similarity(x, center, dim=-1).numpy()
        rms = x.square().mean(-1).sqrt().numpy()
        # A bounded randomized PCA fit. Never construct a pixels-by-pixels matrix.
        centered = flat - flat.mean(0)
        _, _, basis = torch.pca_lowrank(centered, q=min(6, *centered.shape), center=False, niter=3)
        colors = centered @ basis[:, :3]
        colors = F.pad(colors, (0, 3 - colors.shape[1])).reshape(*x.shape[:2], 3).numpy()
        pca = np.uint8(255 * _unit(colors))
        summary[name] = {
            "shape": list(x.shape),
            "rms_mean": float(rms.mean()),
            "rms_std": float(rms.std()),
            "center_cosine_mean": float(sim.mean()),
        }
        rows.append(
            np.hstack(
                [
                    _cell(marked, name),
                    _cell(pca, "PCA / 3 channels"),
                    _cell(_heat(rms), "RMS"),
                    _cell(_heat(sim), "Cosine to center"),
                ]
            )
        )
    _save(path, np.vstack(rows))
    return summary


def _attention(path, rgb, probs, qids, attention, threshold, coarse=None):
    rows = []
    report = {}
    for q in qids:
        cells = [_cell(rgb, f"Q{q:02}  RGB")]
        report[q] = {}
        for layer in (14, 20):
            if layer == 20 and coarse is not None:
                # Fixed probability scale across slots, including empty slots.
                p14 = coarse[q].float().sigmoid().cpu().numpy()
                heat14 = cv2.applyColorMap(np.uint8(p14 * 255), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
                cells.append(_cell(heat14, f"L14 mask   max {p14.max():.2f}"))
                report[q]["coarse_peak"] = float(p14.max())
            heat = attention[layer][-1, q]
            mass = float(heat.sum())
            p = heat.flatten() / max(mass, 1e-12)
            entropy = float(-torch.special.xlogy(p, p).sum()) / max(math.log(p.numel()), 1e-8)
            report[q][layer] = {"patch_mass": mass, "normalized_patch_entropy": entropy}
            up = cv2.resize(heat.numpy(), rgb.shape[:2][::-1])
            overlay = cv2.addWeighted(rgb, 0.45, _heat(up), 0.55, 0)
            cells.append(_cell(overlay, f"L{layer}  patches {mass:.2f}  H {entropy:.2f}"))
        mask = probs[q] >= threshold
        cells.append(_cell(_overlay(rgb, mask.astype(np.int32), "")[38:], "Independent mask"))
        rows.append(np.hstack(cells))
    _save(path, np.vstack(rows))
    return report


def _timeline(path, frames, out, slots, active, vis, threshold):
    tokens = F.normalize(out["entity_tokens"][0].float(), dim=-1)
    series = {}
    rows = [np.hstack([_cell(f, f"Frame {i + 1}", 210, 120) for i, f in enumerate(frames)])]
    for q in slots:
        area = []
        panels = []
        for t, rgb in enumerate(frames):
            mask = (out["mask_logits"][0, t, q].float().sigmoid() >= threshold).cpu().numpy()
            area.append(float(mask.mean()))
            panel = _overlay(rgb, mask.astype(np.int32), "")[38:]
            state = "on" if active[t, q] else "off"
            panels.append(_cell(panel, f"Q{q:02}   {vis[t, q]:.2f}   {state}", 210, 120))
        rows.append(np.hstack(panels))
        series[q] = {
            "visibility": vis[:, q].tolist(),
            "active": active[:, q].tolist(),
            "area": area,
            "adjacent_token_cosine": (tokens[1:, q] * tokens[:-1, q]).sum(-1).tolist(),
        }
    _save(path, np.vstack(rows))
    return series


def mask_profile(out, hands):
    """Last-frame raw object predictions, before ownership and duplicate filtering."""
    scores = out.get("raw_visibility_logits", out["visibility_logits"])[0, -1, hands:].sigmoid()
    probs = out.get("raw_mask_logits", out["mask_logits"])[0, -1, hands:].float().sigmoid()
    active = scores >= 0.5
    result = {"active": int(active.sum())}
    raw = (probs >= 0.5).flatten(1).float()
    area = raw.sum(1)
    inter = raw @ raw.T
    duplicate = (inter / (area[:, None] + area[None, :] - inter).clamp_min(1) >= 0.7).triu(1)
    retained = out["visibility_logits"][0, -1, hands:].sigmoid() >= 0.5
    result["raw_duplicate_pairs"] = int((duplicate & active[:, None] & active[None, :]).sum())
    result["retained_duplicate_pairs"] = int(
        (duplicate & retained[:, None] & retained[None, :]).sum()
    )
    for threshold in (0.3, 0.5, 0.7):
        masks = (probs[active] >= threshold).byte().cpu().numpy()
        areas = masks.sum((1, 2))
        result[str(threshold)] = {
            "empty": int((areas == 0).sum()),
            "tiny_nonempty": int(
                ((areas > 0) & (areas < 0.001 * probs.shape[-2] * probs.shape[-1])).sum()
            ),
        }
        if threshold == 0.5:
            fragments = []
            for mask in masks:
                if mask.any():
                    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2][
                        1:, cv2.CC_STAT_AREA
                    ]
                    fragments.append(float(1 - stats.max() / stats.sum()))
            result["mean_fraction_outside_largest"] = (
                float(np.mean(fragments)) if fragments else None
            )
    return result


def isolate_masks(model, batch, device, baseline, hands):
    result = {"window": mask_profile(baseline, hands)}

    def run(name, **changes):
        out, _ = forward_window(
            model, {**batch, **changes}, device, use_memory=False, segment_actions=False
        )
        result[name] = mask_profile(out, hands)

    rgb = batch["rgb"]
    if rgb.shape[1] > 1:
        run(
            "last_only", rgb=rgb[:, -1:], frame_timestamps_sec=batch["frame_timestamps_sec"][:, -1:]
        )
        run("repeated_last", rgb=rgb[:, -1:].expand_as(rgb).contiguous())
        layers = list(model.entity_interactions.values())
        old = [layer.temporal for layer in layers]
        if any(m is not None for m in old):
            try:
                for layer in layers:
                    layer.temporal = None
                run("without_temporal")
            finally:
                for layer, module in zip(layers, old, strict=True):
                    layer.temporal = module
    detail = model.entity_head.detail
    if detail is not None:
        try:
            model.entity_head.detail = None
            run("without_detail")
        finally:
            model.entity_head.detail = detail
    return result


def decoder_masks(folder, rgb, out, selected):
    rows = []
    for q in selected:
        cells = [_cell(rgb, f"Q{q:02} RGB")]
        for i, layer in enumerate(out["aux_mask_logits"][0, -1]):
            heat = layer[q].float().sigmoid().cpu().numpy()
            cells.append(
                _cell(
                    cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_VIRIDIS)[:, :, ::-1],
                    f"Decoder {i + 1}",
                )
            )
        for key, title in (("raw_mask_logits", "Raw"), ("mask_logits", "Resolved")):
            mask = (out[key][0, -1, q] >= 0).int().cpu().numpy()
            cells.append(_cell(_overlay(rgb, mask, "")[38:], title))
        rows.append(np.hstack(cells))
    _save(folder / "decoder_masks.jpg", np.vstack(rows))


@torch.inference_mode()
def visualize(root, name, batch, model, device, cfg, labels, category_names):
    model.eval()
    out, features, attn = _capture(model, batch, device)
    t = batch["rgb"].shape[1] - 1
    frames = batch["rgb"][0].permute(0, 2, 3, 1).mul(255).round().clamp(0, 255).byte().numpy()
    rgb = frames[-1]
    folder = root / name
    folder.mkdir()
    key = "anticipation" if name == "epic" else name
    query = query_preview(batch, out, t, cfg.evaluation, folder, key, "probe")
    vis, active, rank = mask_scores(out, cfg.evaluation)
    ranking = rank if "mask_quality_logits" in out else vis
    hands = query["hand_count"]
    selected = list(range(hands)) if name != "entity" else []
    record = None
    if name == "epic":
        image, record = action_preview(
            model,
            batch,
            device,
            labels,
            evaluation=cfg.evaluation,
            category_names=category_names,
            out=out,
        )
        _save(folder / "grounding.jpg", image)
        main = record.get("grounding", {}).get("action_slot")
        if main is not None:
            selected.append(main)
    if query.get("target_slot") is not None:
        selected.append(query["target_slot"])
    order = ranking[0, :, hands:].amax(0).argsort(descending=True).tolist()
    selected = list(dict.fromkeys(selected + [q + hands for q in order]))[:8]
    details = {
        "frame": t + 1,
        "slots": selected,
        "frame_indices": batch["frame_indices"][0].tolist(),
        "features": _features(folder / "features.jpg", rgb, features),
        "attention": _attention(
            folder / "attention.jpg",
            rgb,
            out["mask_logits"][0, t].float().sigmoid().cpu().numpy(),
            selected,
            attn,
            cfg.evaluation.mask_threshold,
            out["coarse_mask_logits"][0, t] if "coarse_mask_logits" in out else None,
        )
        if attn
        else {},
        "mask_probe": isolate_masks(model, batch, device, out, hands),
    }
    if "aux_mask_logits" in out:
        decoder_masks(folder, rgb, out, selected)
    if name == "epic":
        details["forecast"] = record
        details["timeline"] = _timeline(
            folder / "timeline.jpg",
            frames,
            out,
            selected,
            active[0].cpu(),
            vis[0].cpu(),
            cfg.evaluation.mask_threshold,
        )
    else:
        ids = batch["annotations"]["instance_map"][0, t].numpy()
        _save(
            folder / "labels.jpg",
            np.hstack(
                [_overlay(rgb, np.zeros_like(ids), "Input"), _overlay(rgb, ids, "Ground truth")]
            ),
        )
    for k in ("best_raw_iou", "best_active_iou", "best_composite_iou"):
        if k in query:
            details[k] = float(np.mean(query[k]))
    z = out["entity_tokens"][0, t, hands:].float()
    sv = torch.linalg.svdvals(z - z.mean(0))
    p = sv / sv.sum().clamp_min(1e-10)
    details["centered_effective_rank"] = (
        float((-torch.special.xlogy(p, p).sum()).exp()) if sv.sum() > 0 else 0.0
    )
    details["active_objects"] = sum(query["active"][hands:])
    return details


def _gradients(model, batch, name, targets, cfg, device):
    weights = loss_weights(cfg.training, model.geometry_config, cfg.anticipation)
    sums, counts = _batch_losses(
        model,
        batch,
        TrainingSource([], targets, False, False),
        cfg.training,
        device,
        weights,
        cfg.anticipation,
        None,
    )
    terms = {
        k: v * weights[k] / counts[k]
        for k, v in sums.items()
        if (k == "coarse_mask" or not k.startswith(("coarse_", "registered_")))
        and k.startswith("future_") == (name == "epic")
    }
    if not terms:
        raise ValueError(f"No supervised losses for {name}")
    groups = (
        "entity_queries",
        "entity_interactions.14.",
        "entity_interactions.20.",
        "entity_head.",
    )
    params = {k: v for k, v in model.named_parameters() if v.requires_grad and k.startswith(groups)}
    grads = torch.autograd.grad(sum(terms.values()), tuple(params.values()), allow_unused=True)
    vectors = {}
    for group in groups:
        parts = [
            g.detach().float().cpu().flatten() if g is not None else torch.zeros(v.numel())
            for (k, v), g in zip(params.items(), grads, strict=True)
            if k.startswith(group)
        ]
        if parts:
            vectors[group.rstrip(".")] = torch.cat(parts)
    norms = {k: float(v.norm()) for k, v in vectors.items()}
    return vectors, {
        "weighted_losses": {k: float(v.detach()) for k, v in terms.items()},
        "gradient_l2": norms,
    }


def _conflicts(samples):
    report = {}
    for a, b in combinations(PAIRS, 2):
        pair = report[f"{a} / {b}"] = {}
        for group in samples[a][0]:
            values = []
            for x, y in zip(samples[a], samples[b], strict=True):
                u, v = x[group], y[group]
                denom = float(u.norm() * v.norm())
                values.append(float(u.dot(v)) / denom if denom > 0 else None)
            valid = [v for v in values if v is not None]
            pair[group] = {
                "cosines": values,
                "mean": sum(valid) / len(valid) if valid else None,
                "negative": sum(v < 0 for v in valid),
                "valid": len(valid),
            }
    return report


def _batches(dataset, indices, name):
    for i in indices:
        item = dataset[i]
        if "_decode_error" in item or (
            name != "epic" and not (item["annotations"]["instance_map"] > 0).any()
        ):
            continue
        yield i, collate_windows([item])


@torch.inference_mode()
def _epic_probe(ds, model, device, evaluation, names, nouns, args):
    """A reproducible validation subset independent of gradient probe sampling."""
    model.eval()
    rows = []
    indices = random.Random(args.seed).sample(range(len(ds)), len(ds))
    for i, batch in _batches(ds, indices, "epic"):
        out, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
        actions = decode_forecasts(out, model.action_labels, noun_labels=model.noun_labels)[
            0
        ].top_actions
        if not actions:
            raise ValueError("EPIC semantic probe needs a noun head")
        r = grounding(out, model, actions[0], evaluation, names, nouns)
        del out
        event = batch["annotations"]["action_segments"][0][0]
        top = r["candidates"][0]
        rows.append(
            {
                "index": i,
                "sample": batch["sample_id"][0],
                "action": actions[0],
                "gt": [event.label, event.noun],
                "hit5": (event.label, event.noun) in actions,
                "target_slot": r["target_slot"],
                "scene_share": r["scene_share"],
                "contributor": top,
            }
        )
        if len(rows) >= args.epic_samples:
            break
    if not rows:
        raise ValueError("EPIC semantic probe found no decodable validation windows")
    mapped = [r for r in rows if r["contributor"]["mapped_noun_id"] is not None]
    known = [r for r in mapped if r["gt"][1] is not None]
    return {
        "windows": len(rows),
        "requested": args.epic_samples,
        "target_scene_first": sum(r["target_slot"] is None for r in rows),
        "scene_first": sum(r["contributor"]["slot"] is None for r in rows),
        "masked": sum(r["contributor"]["frame"] is not None for r in rows),
        "different_slots": sum(r["target_slot"] != r["contributor"]["slot"] for r in rows),
        "mapped": len(mapped),
        "agreement_with_prediction": sum(r["contributor"]["agrees_with_action"] for r in mapped)
        / len(mapped)
        if mapped
        else None,
        "agreement_with_gt_noun": sum(
            r["contributor"]["mapped_noun_id"] == r["gt"][1] for r in known
        )
        / len(known)
        if known
        else None,
        "gt_comparable": len(known),
        "action_hit5": sum(r["hit5"] for r in rows) / len(rows),
        "rows": rows,
    }


def _dashboard(root, report):
    html = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>E3A 诊断</title>
<style>body{background:#111a26;color:#dbeaf7;font:16px/1.7 sans-serif;margin:3% auto;width:94%;max-width:1400px}
img{max-width:100%}a,h2{color:#63dfca}td,th{padding:5px 16px;border-bottom:1px solid #405166}summary{cursor:pointer}</style>
<h1>E3A 模型诊断</h1><a href="summary.json">查看原始统计</a> · <a href="#entity">EntitySeg</a> · <a href="#visor">VISOR</a> · <a href="#epic">EPIC</a>
<p>特征图逐层独立着色，PCA 颜色不能跨层比较。十字标记为余弦相似度的参考位置。注意力图为多头均值，patches 表示图像块获得的总权重，H 为归一化空间熵。颜色按图拉伸，权重很小时亮区也可能很显眼。</p>
<p>独立掩码保留未激活的槽位。时间图每行固定同一个 Query 编号，不能据此认定它始终跟踪同一物体。VISOR 未标注区域可能包含真实目标。</p>"""
    ]
    if "epic_probe" in report:
        p = report["epic_probe"]

        def rate(key):
            return "无可比样本" if p[key] is None else f"{p[key]:.1%}"

        html.append(f"""<h2>EPIC 动作与实体语义</h2>
        <p>验证窗口 {p["windows"]} 个，动作 Top-5 命中率 {rate("action_hit5")}。目标先验最高为场景的有 {p["target_scene_first"]} 个。贡献最大的候选是场景的有 {p["scene_first"]} 个，有可显示掩码的有 {p["masked"]} 个。目标概率最高和动作贡献最大不一致的有 {p["different_slots"]} 个。</p>
        <p>在能映射类别的 {p["mapped"]} 个窗口中，实体类别与预测动作名词一致的比例为 {rate("agreement_with_prediction")}。与标注名词可比较的有 {p["gt_comparable"]} 个，一致率为 {rate("agreement_with_gt_noun")}。类别相同不能证明找对了具体实例。Share 是模型打分中的占比，不能用来证明因果关系。</p>""")
    if report["conflicts"]:
        html.append(
            "<h2>训练样本的梯度方向</h2><p>比较 EPIC 预测损失与两个分割数据源的各自加权任务损失，排除几何辅助项。负值表示这对样本梯度方向相反，不能单独证明任务间存在持续干扰。零梯度不计入有效对数。</p><table><tr><th>来源</th><th>参数</th><th>平均余弦</th><th>负值 / 有效对数</th></tr>"
        )
        for pair, groups in report["conflicts"].items():
            for group, d in groups.items():
                mean = "—" if d["mean"] is None else f"{d['mean']:.3f}"
                html.append(
                    f"<tr><td>{pair}</td><td>{group}</td><td>{mean}</td><td>{d['negative']} / {d['valid']}</td></tr>"
                )
        html.append("</table>")
    for name in PAIRS:
        html.append(f'<h2 id="{name}">{name} · 验证样本 {report[name]["index"]}</h2>')
        for image in sorted((root / name).glob("*.jpg")):
            if "latest" not in image.name:
                html.append(
                    f'<details open><summary>{image.stem}</summary><img loading="lazy" src="{name}/{image.name}"></details>'
                )
    (root / "dashboard.html").write_text("\n".join(html) + "</html>", encoding="utf8")


def diagnose(model, sources, arch, cfg, device, args, epoch, batch_no, category_names=None):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"e3a_e{epoch:03}_b{batch_no:06}_i{args.index}.zip"
    report = {"epoch": epoch, "batch": batch_no, "seed": args.seed, "conflicts": {}}
    samples = {}
    epic_root = sources["epic"].data.epic_annotations
    labels = (epic_names(epic_root, "verb"), epic_names(epic_root, "noun"))
    with TemporaryDirectory(dir=output) as temp:
        root = Path(temp)
        for name in PAIRS:
            source = sources[name]
            print(f"{name} validation probes", flush=True)
            ds = build_dataset(source, "val")
            selected = next(_batches(ds, range(args.index, len(ds)), name), None)
            if selected is None:
                raise ValueError(f"No valid {name} sample from index {args.index}")
            i, batch = selected
            if name == "epic":
                if category_names is None:
                    category_names = training_names([build_dataset(sources["visor"], "train")])
                report["visor_names"] = category_names
                report["visor_to_noun"] = noun_links(category_names, labels[1])
            report[name] = {
                "index": i,
                **visualize(root, name, batch, model, device, cfg, labels, category_names),
            }
            if name == "epic" and args.epic_samples:
                print(f"EPIC semantic probe, up to {args.epic_samples} windows", flush=True)
                report["epic_probe"] = _epic_probe(
                    ds, model, device, cfg.evaluation, category_names, labels[1], args
                )
            del ds
            if args.grad_samples:
                model.train()
                configure_backbone_mode(model)
                ds = build_dataset(source, "train")
                if name == "visor" and category_names is None:
                    category_names = training_names([ds])
                targets = anticipation_targets(source, arch, None)
                samples[name] = []
                rows = report[name]["train"] = []
                for i, batch in _batches(ds, rng.sample(range(len(ds)), len(ds)), name):
                    print(f"{name} gradient {len(rows) + 1}/{args.grad_samples}", flush=True)
                    vector, stats = _gradients(model, batch, name, targets, cfg, device)
                    samples[name].append(vector)
                    rows.append({"index": i, **stats})
                    if len(rows) == args.grad_samples:
                        break
                if len(rows) != args.grad_samples:
                    raise ValueError(
                        f"Only {len(rows)} valid {name} examples. Reduce --grad-samples."
                    )
                del ds
        if samples:
            report["conflicts"] = _conflicts(samples)
        (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        _dashboard(root, report)
        with (
            atomic_output(archive) as pending,
            zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED) as z,
        ):
            for path in sorted(root.rglob("*")):
                if path.is_file() and "latest" not in path.name:
                    z.write(path, path.relative_to(root))
    print(f"Saved {archive} (includes RGB samples)")
