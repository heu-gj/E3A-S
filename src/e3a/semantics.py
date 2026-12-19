"""Conservative links between VISOR training labels and the EPIC noun vocabulary."""

import csv
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F


def epic_names(root, kind):
    path = Path(root).expanduser() / f"EPIC_100_{kind}_classes.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig") as stream:
        return {
            row["id"].strip(): row["key"].strip()
            for row in csv.DictReader(stream)
            if row.get("id") and row.get("key")
        }


def training_names(datasets):
    names = defaultdict(set)
    for ds in datasets:
        for i, aliases in getattr(ds, "category_names", {}).items():
            names[i].update(aliases)
    # No majority guesses for ambiguous IDs, and never infer names from validation data.
    return {i: next(iter(v)) for i, v in names.items() if len(v) == 1}


def noun_links(names, nouns):
    """Only exact, unambiguous keys. Numeric IDs are unrelated across datasets."""
    by_name = defaultdict(set)
    for key, value in nouns.items():
        by_name[" ".join(value.casefold().split())].add(key)
    result = {}
    for i, value in names.items():
        key = " ".join(value.casefold().split())
        if (
            key
            and key not in {"left hand", "right hand", "hand", "left glove", "right glove"}
            and len(by_name[key]) == 1
        ):
            result[i] = next(iter(by_name[key]))
    return result


def semantic_consistency(entity_logits, noun_logits, indices, expected):
    """KL from detached mapped class probabilities to one verified slot's noun head."""
    mapping = torch.as_tensor(indices, device=entity_logits.device)
    prob = entity_logits.detach().float().softmax(-1)
    # Do not distill an incorrect or unmapped teacher prediction.
    if mapping[prob.argmax()].item() != expected:
        return None
    keep = mapping >= 0
    teacher = torch.zeros_like(noun_logits, dtype=torch.float32)
    teacher.scatter_add_(0, mapping[keep], prob[keep])
    teacher = teacher / teacher.sum().clamp_min(1e-12)
    return F.kl_div(noun_logits.float().log_softmax(-1), teacher, reduction="sum")
