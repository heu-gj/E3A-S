"""Live progress in terminals and periodic records in redirected runs."""

import json
import os
import shutil
import sys
import time

import torch

from .distributed import rank


class Progress:
    def __init__(self, directory, epoch, epochs, phase, total, every, offset=0, sources=()):
        self.sources = sources
        self.directory = directory
        self.phase = phase
        self.epoch, self.epochs = epoch, epochs
        self.total, self.every, self.offset = total, every, offset
        self.live = sys.stdout.isatty() or os.getenv("E3A_LIVE") == "1"
        self.width = shutil.get_terminal_size((110, 24)).columns - 1
        self.started = time.monotonic()
        self.latest = {}
        self.failed = 0
        self.update(offset, start=True)

    def filter(self, batch):
        if isinstance(batch, dict) and "_decode_errors" in batch:
            batch = batch.copy()
            errors = batch.pop("_decode_errors")
            self.failed += len(errors)
            path = self.directory / f"decode_errors_rank{rank()}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf8") as out:
                for error in errors:
                    print(
                        json.dumps(dict(epoch=self.epoch, phase=self.phase, **error)),
                        file=out,
                    )
                    print(
                        f"[rank {rank()}] excluded {error['sample']} {error['error']}",
                        flush=True,
                    )
        return batch

    def track(self, batches):
        for i, batch in enumerate(batches, 1):
            batch = self.filter(batch)
            if not isinstance(batch, dict) or batch:
                yield batch
            self.update(i)

    def update(self, i, *, start=False, **fields):
        if not self.every or rank():
            return
        log = start or i == self.total or i % self.every == 0 or i == self.offset + 1
        if not log and not self.live:
            return
        elapsed = time.monotonic() - self.started
        speed = (i - self.offset) / max(elapsed, 1e-8)
        eta = round((self.total - i) / speed) if speed else None
        duration = "--" if eta is None else f"{eta // 3600:02}:{eta // 60 % 60:02}:{eta % 60:02}"
        ratio = i / max(1, self.total)
        gpu = torch.cuda.memory_reserved() / 2**30 if torch.cuda.is_available() else 0
        train = self.phase == "train"
        prefix = f"{self.epoch}/{self.epochs: <3} {self.phase:<10} {gpu:5.1f}G"
        header = "Epoch Stage      GPU_mem"
        trio = "visor" in self.sources
        if train and self.width >= 96:
            header += "    EPIC  Entity" + ("   VISOR" if trio else "") + "      LR"

            def loss(key):
                return f"{self.latest[key]:7.3f}" if key in self.latest else "      -"

            prefix += f" {loss('epic')} {loss('entity')}"
            if trio:
                prefix += f" {loss('visor')}"
            prefix += f" {fields.get('lr', 0):7.1g}"
        if train and 78 <= self.width < 96:
            header += "   EPIC Entity"
            prefix += "".join(
                f"{self.latest[k]:6.2f}" if k in self.latest else "     -"
                for k in ("epic", "entity")
            )
        if self.width < 78:
            prefix = f"{self.epoch}/{self.epochs} {self.phase}"
            header = "Epoch Stage"
        suffix = f"{i}/{self.total} {speed:.2f}it/s ETA {duration}"
        if self.width < (110 if trio else 96):
            suffix = f"{i}/{self.total} {duration}"
        width = max(1, min(38, self.width - len(prefix) - len(suffix) - 11))
        bar = ("━" * int(width * ratio)).ljust(width, "─")
        row = f"{prefix} {ratio:6.1%} {bar} {suffix}"
        if train and fields.get("timing_ms"):
            if self.live:
                print()
            columns = {
                "future_target": "Target",
                "future_verb": "Verb",
                "future_noun": "Noun",
                "future_action": "Action",
                "future_semantic": "SemKL",
                "mask_bce": "Mask",
                "mask_dice": "Dice",
                "mask_boundary": "Edge",
                "mask_quality": "Quality",
                "coarse_mask": "Coarse",
                "aux_mask": "Aux",
                "ownership": "Owner",
                "object_noun": "ObjNoun",
                "entity_category": "Category",
                "redundant_mask": "Overlap",
                "duplicate": "Dup",
                "entity_no_object": "NoObj",
                "visibility": "Vis",
                "contact": "Contact",
            }
            print(
                f"Updates {fields['step']} | skipped {fields['skipped']} | LR {fields['lr']:.3g} | elapsed {elapsed / 60:.1f} min"
            )
            for name, parts in fields["losses"].items():
                print(
                    f"  {name:<7} "
                    + "  ".join(
                        f"{label} {parts[k]:.3f}" for k, label in columns.items() if k in parts
                    )
                )
            print("  Rank0 ms/batch       Data   Forward   Loss+DDP   Backward   Update")
            for name, values in fields["timing_ms"].items():
                print(
                    f"  {name:<8} n={values['batches']:<3}"
                    + "".join(
                        f"{values[k]:10.1f}"
                        for k in ("data", "forward", "loss", "backward", "update")
                    )
                )
        if start or fields.get("timing_ms"):
            print(
                header
                + (
                    "    Progress   Batches   Speed   ETA"
                    if self.width >= 96
                    else "    Progress  Batches   ETA"
                ),
                flush=True,
            )
        if self.live:
            print(
                "\r" + row[: self.width].ljust(self.width),
                end="\n" if i == self.total else "",
                flush=True,
            )
        else:
            print(row, flush=True)
        if not log:
            return
        if self.live and fields.get("timing_ms") and i != self.total:
            print()
        record = dict(
            time=time.time(),
            epoch=self.epoch,
            phase=self.phase,
            batch=i,
            total=self.total,
            eta_sec=eta,
            gpu_reserved_gib=gpu,
            batches_per_sec=speed,
            latest_loss=self.latest,
            local_decode_failures=self.failed,
            **fields,
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "progress.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(record, allow_nan=False), file=out)


def validation_table(results):
    columns = {
        "MaskIoU": "mean_mask_iou",
        "AnnPrec": "annotated_mask_precision",
        "DupRate": "duplicate_rate",
        "Masks@75": "mask_recall75",
        "Small@75": "small_mask_recall75",
        "EdgeIoU": "inner_edge_iou_2px",
        "HandRec": "hand_mask_recall",
    }
    print(f"{'Val':<12} {'Windows':>8} {'Excluded':>8}" + "".join(f"{k:>11}" for k in columns))
    for name, result in results.items():
        m = result.metrics
        row = f"{name:<12} {m.get('windows', '-'):>8} {m.get('excluded_decode_windows', 0):>8}"
        for key in columns.values():
            row += f"{m[key]:11.2%}" if m.get(key) is not None else f"{'-':>11}"
        print(row, flush=True)
        extra = {
            "ActiveQ": "active_queries_per_labeled_frame",
            "ContactAcc(matched)": "matched_contact_accuracy",
            "ContactRec": "contact_recall",
        }
        if m.get("visible_targets") or m.get("contact_labels"):
            print(
                "  "
                + "  ".join(
                    f"{label} "
                    + (
                        format(m[key], ".2f" if label == "ActiveQ" else ".2%")
                        if m.get(key) is not None
                        else "-"
                    )
                    for label, key in extra.items()
                )
                + f"  Contacts matched {m.get('contact_matched', 0)}/{m.get('contact_labels', 0)}",
                flush=True,
            )
        if m.get("before_quality_mask_recall75") is not None:
            print(
                f"  Before quality filter: ActiveQ {m['before_quality_active_queries_per_labeled_frame']:.2f}  Masks@75 {m['before_quality_mask_recall75']:.2%}",
                flush=True,
            )
        if "future_action_top5_macro_recall" in m:
            action = {
                "Verb@1": "future_verb_accuracy_all",
                "VerbR5": "future_verb_top5_macro_recall",
                "NounR5": "future_noun_top5_macro_recall",
                "ActionR5": "future_action_top5_macro_recall",
            }
            if m.get("scene_top1_rate") is not None:
                action.update(
                    {
                        "Scene@1": "scene_top1_rate",
                        "NoSceneR5": "object_only_action_r5",
                        "PairedR5": "paired_action_r5",
                        "SwapR5": "shuffled_object_action_r5",
                    }
                )
            print(
                "  Anticipation  "
                + "  ".join(
                    f"{label} {m[key]:.2%}" if m.get(key) is not None else f"{label} -"
                    for label, key in action.items()
                ),
                flush=True,
            )
