"""Paired forecast interventions and isolated, single-window gradient probes."""

from collections import defaultdict
from itertools import combinations

import torch


def interventions(head, inputs, kept, donor=None):
    """Replay the final readout with its original post-resolution eligibility."""
    (x, v, p), kwargs = inputs
    if not head.hand_slots or p is None:
        raise ValueError("Expected V3.1 forecast inputs")
    hands = head.hand_slots
    for mode in (
        "baseline",
        "no_hands",
        "no_objects",
        "no_pointer",
        "reverse",
        "last",
        "swap_objects",
    ):
        y, w, prior = x.clone(), v.clone(), p.clone()
        opts = {k: a.clone() if a is not None else None for k, a in kwargs.items()}
        valid = opts["frame_valid"]
        context = opts["temporal_context"]
        eligible = kept.clone()
        if mode in ("no_hands", "no_objects"):
            slots = slice(hands) if mode == "no_hands" else slice(hands, None)
            y[:, :, slots] = 0
            w[:, :, slots] = -torch.inf
            prior[:, slots] = 0
            eligible[:, slots] = False
            if context is not None:
                context[:, slots] = 0
        elif mode == "reverse":
            y, w = y.flip(1), w.flip(1)
            if valid is not None:
                opts["frame_valid"] = valid.flip(1)
        elif mode == "last":
            y, w = y[:, -1:], w[:, -1:]
            prior = w.sigmoid().amax(1)
            if valid is not None:
                opts["frame_valid"] = valid[:, -1:]
            opts["temporal_context"] = None
        elif mode == "swap_objects":
            if donor is None:
                continue
            ((dy, dw, dp), other), other_kept = donor
            if dy.shape != y.shape:
                continue
            y[:, :, hands:] = dy[:, :, hands:]
            w[:, :, hands:] = dw[:, :, hands:]
            prior[:, hands:] = dp[:, hands:]
            eligible[:, hands:] = other_kept[:, hands:]
            if context is not None:
                context[:, hands:] = other["temporal_context"][:, hands:]
            if valid is not None and valid.shape[-1] == x.shape[2]:
                valid[:, :, hands:] = other["frame_valid"][:, :, hands:]
        if mode == "no_pointer":
            with head.pointer.register_forward_hook(lambda m, a, o: torch.zeros_like(o)):
                pred = head(y, w, prior, **opts)
        else:
            pred = head(y, w, prior, **opts)
        pred["future_target_logits"][:, :-1].masked_fill_(~eligible, -torch.inf)
        yield mode, pred


def forecast(model, inputs, out, batch, donor):
    from .evaluation.anticipation import decode_forecasts

    event = batch["annotations"]["action_segments"][0][0]
    gt = (event.label, event.noun)
    if gt[1] is None:
        raise ValueError("EPIC requires noun labels")
    kept = (
        out["instance_score_logits"].sigmoid() >= model.geometry_config.visibility_threshold
    ).any(1)
    rows = {}
    for mode, pred in interventions(model.anticipation_head, inputs, kept, donor):
        if mode == "baseline":
            for k, value in pred.items():
                torch.testing.assert_close(value, out[k])
        f = decode_forecasts(pred, model.action_labels, noun_labels=model.noun_labels)[0]
        row = {"top_action": f.top_actions[0]}
        for key, target, ranking in [
            ("verb", gt[0], f.top_verbs),
            ("noun", gt[1], f.top_nouns),
            ("action", gt, f.top_actions),
        ]:
            for n in (1, 5):
                row[f"{key}@{n}"] = int(target in ranking[:n])
        rows[mode] = row
    return dict(gt=gt, sample=batch["sample_id"][0], scores=rows), (inputs, kept)


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        for mode, score in row["scores"].items():
            groups[mode].append((score, row["scores"]["baseline"]))
    result = {}
    for mode, pairs in groups.items():
        n = len(pairs)
        result[mode] = dict(
            n=n,
            changed=sum(s["top_action"] != b["top_action"] for s, b in pairs) / n,
            accuracy={k: sum(s[k] for s, b in pairs) / n for k in pairs[0][0] if "@" in k},
            paired_delta={
                k: sum(s[k] - b[k] for s, b in pairs) / n for k in pairs[0][0] if "@" in k
            },
        )
    return result


def section(name):
    parts = name.split(".")
    if parts[0] == "backbone" and "aggregator" in parts:
        return ".".join(parts[:5])
    return ".".join(
        parts[:3]
        if name.startswith("entity_head.layers.")
        else parts[:2]
        if parts[0] in ("anticipation_head", "entity_head")
        else parts[:1]
    )


def gradients(model, batch, targets, cfg, device):
    from .training.loop import _batch_losses, loss_weights
    from .training.sources import TrainingSource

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
    terms = {k: v * weights[k] / counts[k] for k, v in sums.items() if counts[k]}
    if not terms:
        raise ValueError("Window has no supervised losses")
    rows = {}
    for k, v in terms.items():
        q = (
            torch.autograd.grad(v, model.entity_queries, retain_graph=True, allow_unused=True)[0]
            if v.requires_grad
            else None
        )
        rows[k] = dict(
            weighted=float(v.detach()), query_l2=float(q.norm()) if q is not None else None
        )
    model.zero_grad(set_to_none=True)
    sum(terms.values()).backward()
    stats = defaultdict(list)
    vectors = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = p.grad
        key = section(name)
        # Fixed coordinate sample for large matrices, identical across tasks.
        step = max(1, (p.numel() + 4095) // 4096)
        vec = (
            torch.zeros((p.numel() + step - 1) // step)
            if g is None
            else g.flatten()[::step].float().cpu().clone()
        )
        vectors[key].append(vec * (step**0.5))
        zero = p.new_zeros((), dtype=torch.float32)
        stats[key].append(
            torch.stack(
                [
                    p.detach().float().norm().square(),
                    g.float().norm().square() if g is not None else zero,
                    (g == 0).sum() if g is not None else zero,
                    zero + p.numel(),
                    zero + (p.numel() if g is None else 0),
                ]
            )
        )
    model.zero_grad(set_to_none=True)
    modules = {}
    for key, values in stats.items():
        p2, g2, z, n, missing = torch.stack(values).sum(0).tolist()
        modules[key] = dict(
            param_l2=p2**0.5,
            grad_l2=g2**0.5,
            missing_fraction=missing / n,
            grad_rms=(g2 / (n - missing)) ** 0.5 if n > missing else None,
            zero_fraction=z / (n - missing) if n > missing else None,
        )
    return dict(losses=rows, modules=modules), {k: torch.cat(v) for k, v in vectors.items()}


def conflicts(samples):
    report = {}
    for a, b in combinations(samples, 2):
        groups = defaultdict(list)
        for x, y in zip(samples[a], samples[b], strict=True):
            for k in x.keys() & y.keys():
                u, v = x[k], y[k]
                denom = float(u.norm() * v.norm())
                groups[k].append(float(u.dot(v)) / denom if denom else None)
        report[f"{a}/{b}"] = {}
        for k, vals in groups.items():
            ok = [v for v in vals if v is not None]
            report[f"{a}/{b}"][k] = dict(
                cosines=vals,
                valid=len(ok),
                mean=sum(ok) / len(ok) if ok else None,
                negative=sum(v < 0 for v in ok),
            )
    return report


@torch.no_grad()
def drift(model, previous):
    """Relative weight change between checkpoints, restricted to aligned tensors."""
    groups = defaultdict(list)
    skipped = []
    for name, p in model.named_parameters():
        if name not in previous or p.shape != previous[name].shape:
            skipped.append(name)
            continue
        ref = previous[name].to(device=p.device, dtype=torch.float32)
        groups[section(name)].append(
            torch.stack([ref.norm().square(), (p.float() - ref).norm().square()])
        )
    values = {}
    for name, items in groups.items():
        base, diff = torch.stack(items).sum(0).tolist()
        values[name] = dict(delta_l2=diff**0.5, relative=(diff / base) ** 0.5 if base else None)
    return dict(modules=values, skipped=skipped)
