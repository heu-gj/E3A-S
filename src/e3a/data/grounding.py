"""Resolve EPIC supervision only from exact historical VISOR annotations."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Grounding:
    target: int = -1
    weak: bool = False
    absent: tuple[int, ...] = ()
    exhaustive_objects: bool = False
    frame: int = -1


def read_links(path):
    links = {}
    if path is None:
        return links
    for line in Path(path).expanduser().read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        uid = row["sample_id"]
        if not uid or uid in links or not row["image"]:
            raise ValueError(f"Invalid or duplicate EPIC link: {uid}")
        if set(row) - {
            "sample_id",
            "image",
            "target_object_id",
            "absent_hands",
            "exhaustive_objects",
        }:
            raise ValueError(f"Unknown EPIC link fields: {uid}")
        absent = row.get("absent_hands", [])
        if (
            not isinstance(absent, list)
            or set(absent) - {"left", "right"}
            or type(row.get("exhaustive_objects", False)) is not bool
        ):
            raise ValueError(f"Invalid visibility labels for {uid}")
        links[uid] = row
    return links


def resolve_grounding(window, link, noun):
    offset = 0
    weak = Grounding()
    for t, frame in enumerate(window.frames):
        if frame.visor_image is None:
            continue
        name = frame.visor_image.name
        objects = window.objects.get(name)
        if objects is None:
            continue
        candidates = []
        ambiguous = False
        for i, obj in enumerate(objects, offset + 1):
            label = str(obj.get("name", "")).strip().casefold()
            if (
                "in_contact_object" in obj
                or obj.get("on_which_hand")
                or label in {"left hand", "right hand", "hand", "left glove", "right glove"}
            ):
                ambiguous |= label not in {"left hand", "right hand"}
                continue
            if link and "target_object_id" in link:
                if obj.get("id") is not None and str(obj["id"]) == str(link["target_object_id"]):
                    candidates.append(i)
            elif noun and label == noun:
                candidates.append(i)
        if link and link["image"] == name:
            target = -1
            if "target_object_id" in link:
                if len(candidates) != 1:
                    raise ValueError(
                        f"Missing or ambiguous target in {name} for {window.narration_id}"
                    )
                target = candidates[0]
            absent = tuple(("left", "right").index(side) for side in link.get("absent_hands", []))
            if absent and ambiguous:
                raise ValueError(f"Ambiguous hand labels in {name}")
            return Grounding(target, False, absent, link.get("exhaustive_objects", False), t)
        if len(candidates) == 1:
            weak = Grounding(candidates[0], True, frame=t)
        elif candidates:
            weak = Grounding()
        offset += len(objects)
    if link:
        raise ValueError(f"Link outside annotated observation window: {window.narration_id}")
    return weak
