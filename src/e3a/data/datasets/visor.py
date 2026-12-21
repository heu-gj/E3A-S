import bisect
import csv
import json
import math
import os
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ...config import DataConfig
from ..cache import cached_arrays
from ..epic_frames import filter_retry_windows, read_window
from ..grounding import Grounding, read_links, resolve_grounding
from ..video import Letterbox, read_frames_with_layout, video_info
from .hoi4d_annotations import ActionSegment


def _video_files(root: Path, split: str) -> dict[str, list[Path]]:
    folder = root / "GroundTruth-SparseAnnotations/rgb_frames" / split
    videos = defaultdict(list)
    for pattern in ("*/*_frame_*.jpg", "*/*/*_frame_*.jpg"):
        for image in folder.glob(pattern):
            video, _, number = image.stem.partition("_frame_")
            participant = video.split("_", 1)[0]
            if number.isdigit() and image.parent in (
                folder / participant,
                folder / participant / video,
            ):
                videos[video].append(image)
    return videos


def _frame_index(name: str) -> int:
    return int(Path(name).stem.rsplit("_", 1)[-1])


def _seconds(timestamp: str) -> float:
    hours, minutes, seconds = map(float, timestamp.split(":"))
    return hours * 3600 + minutes * 60 + seconds


def _csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _epic_event(row, start):
    if "verb_class" not in row:
        return None
    return ActionSegment(
        row["verb_class"], start, _seconds(row["stop_timestamp"]), row.get("noun_class")
    )


def _epic_windows(rows, frames, count, stride, gap, lookback):
    times = [frame.timestamp for frame in frames]
    for row in rows:
        start = _seconds(row["start_timestamp"])
        stop = bisect.bisect_right(times, start - gap)
        begin = stop - 1 - (count - 1) * stride
        if begin < 0 or times[begin] < start - gap - lookback:
            continue
        yield (
            frames[begin:stop:stride],
            _epic_event(row, start),
            row["narration_id"],
            start - gap,
        )


def _labels(objects: list[dict], size: tuple[int, int], source: tuple[int, int]):
    ids = np.zeros(size, dtype=np.int32)
    semantic = np.zeros_like(ids)
    scale = (size[1] / source[1], size[0] / source[0])
    for index, obj in enumerate(objects, start=1):
        mask = np.zeros(size, dtype=np.uint8)
        for polygon in obj["segments"]:
            if len(polygon) >= 3:
                cv2.fillPoly(mask, [np.rint(np.asarray(polygon) * scale).astype(np.int32)], 1)
        inside = mask != 0
        occupied = inside & (ids != 0)
        ids[inside] = index
        semantic[inside] = int(obj["class_id"])
        ids[occupied] = semantic[occupied] = -1
    return ids, semantic


def _hand_ids(
    objects: list[dict],
    offset: int,
    exhaustive: bool,
    *,
    ignore: list[int] | None = None,
) -> list[int]:
    """Per side: positive frame-local ID, confirmed absent (0), or unknown (-1)."""
    hands = [[], []]
    ambiguous = False
    for instance, obj in enumerate(objects, offset + 1):
        name = str(obj.get("name", "")).casefold().strip()
        worn = str(obj.get("on_which_hand", "")).casefold().strip()
        if not worn and name in {"left glove", "right glove"} and "in_contact_object" in obj:
            worn = name.split()[0]
        if name == "left hand" or worn in {"left", "left hand"}:
            hands[0].append(instance)
        elif name == "right hand" or worn in {"right", "right hand"}:
            hands[1].append(instance)
        elif name == "hand" or "in_contact_object" in obj:
            ambiguous = True
            if ignore is not None:
                ignore.append(instance)
    if ignore is not None:
        for ids in hands:
            if len(ids) > 1:
                ignore.extend(ids)
    missing = 0 if exhaustive and not ambiguous else -1
    return [ids[0] if len(ids) == 1 else -1 if ids else missing for ids in hands]


def _contacts(objects: list[dict], offset: int):
    ids = {obj["id"]: index for index, obj in enumerate(objects, offset + 1) if "id" in obj}
    for actor, obj in enumerate(objects, offset + 1):
        target = obj.get("in_contact_object")
        if target == "hand-not-in-contact":
            yield actor, 0
        elif target == "none-of-the-above":
            yield actor, -1
        elif isinstance(target, str) and target in ids and ids[target] != actor:
            yield actor, ids[target]


@dataclass(frozen=True)
class _Frame:
    index: int
    timestamp: float
    path: Path
    visor_image: Path | None


def _visor_images(files: list[Path], mapping: dict | None) -> dict[int, Path]:
    images = {}
    for image in sorted(files):
        name = mapping.get(image.name) if mapping is not None else image.name
        if name is not None and (index := _frame_index(name)) >= 1:
            images.setdefault(index, image)
    return images


def _epic_rgb_folders(root: Path, videos) -> dict[str, Path]:
    folders = {}
    for video in videos:
        participant = video.split("_", 1)[0]
        for path in (root / participant / "rgb_frames" / video, root / video):
            if path.is_dir():
                folders[video] = path
                break
        else:
            # Original EPIC releases and the 500 GB subset use Pxx/videos/Pxx_yy.MP4.
            for ext in (".MP4", ".mp4"):
                path = root / participant / "videos" / (video + ext)
                if path.is_file():
                    folders[video] = path
                    break
    return folders


def _epic_rgb_windows(rows, folder, fps, config, visor_images, coverage):
    """Sample one-based, full-rate EPIC frames on a backwards time grid."""
    video_length = None
    if folder.is_file():
        video_length, fps, _ = video_info(folder)
    count = config.frames_per_window
    period = config.epic_sample_period_sec
    if count > 1 and period * fps < 1:
        raise ValueError(f"epic_sample_period_sec is shorter than one frame at {fps} FPS.")
    for row in rows:
        start = _seconds(row["start_timestamp"])
        cutoff = start - config.epic_gap_sec
        if not math.isfinite(cutoff):
            raise ValueError(f"Invalid EPIC start timestamp for {row['narration_id']}.")
        frames = []
        for lag in range(count):
            target = cutoff - lag * period
            # Round down. Never round a near-boundary prediction into the gap.
            index = math.floor(target * fps) + 1
            if (index - 1) / fps > target:
                index -= 1
            if frames:
                index = min(index, frames[-1].index - 1)
            timestamp = (index - 1) / fps
            if index < 1 or timestamp < cutoff - config.epic_lookback_sec:
                coverage["insufficient_history"] += 1
                break
            if video_length is not None:
                image = folder
                missing = index > video_length
            else:
                image = folder / f"frame_{index:010d}.jpg"
                missing = not image.is_file()
            if missing:
                coverage["missing_rgb_windows"] += 1
                break
            frames.append(_Frame(index, timestamp, image, visor_images.get(index)))
        else:
            yield frames[::-1], _epic_event(row, start), row["narration_id"], cutoff


def _epic_coverage(windows):
    groups = defaultdict(set)
    labeled_frames = 0
    for window in windows:
        key = (window.video, tuple(frame.index for frame in window.frames))
        event = window.event
        groups[key].add((event.label, event.noun) if event else None)
        labeled_frames += sum(
            frame.visor_image is not None and frame.visor_image.name in window.objects
            for frame in window.frames
        )
    return {
        "annotated_frame_occurrences": labeled_frames,
        "unique_rgb_windows": len(groups),
        "conflicting_rgb_windows": sum(len(labels) > 1 for labels in groups.values()),
    }


@dataclass(frozen=True)
class _Observation:
    video: str
    objects: dict[str, list[dict]]
    frames: list[_Frame]
    event: ActionSegment | None
    narration_id: str
    protocol_cutoff: float | None
    grounding: Grounding = field(default_factory=Grounding)


class VISORDataset(Dataset):
    """Read VISOR frames or EPIC RGB windows with optional frame-matched VISOR masks."""

    def __init__(
        self,
        config: DataConfig,
        split: str,
        sequence_ids: list[str],
        *,
        separate_hands: bool = False,
    ) -> None:
        if config.epic_annotations is None:
            raise ValueError(
                "Set data.epic_annotations to the EPIC-100 CSV directory for frame timing."
            )
        root = Path(config.root).expanduser() if config.root is not None else None
        epic_protocol = config.source == "epic_visor"
        self.frame_root = os.environ.get("E3A_EPIC_FRAMES") if epic_protocol else None
        self.frame_quality = (
            int(os.environ.get("E3A_JPEG_QUALITY", "95")) if self.frame_root else None
        )
        self.skip_bad_rgb = epic_protocol and split in ("train", "val") and config.epic_skip_bad_rgb
        self.dense_rgb = config.epic_rgb_root is not None
        self.separate_hands = separate_hands
        self.exhaustive_hands = config.visor_exhaustive_hands
        media_splits = (split,)
        if (
            epic_protocol
            and split != "test"
            and (split != "train" or not config.epic_use_visor_train_only)
        ):
            media_splits = ("train", "val")
        separate = config.epic_separate_visor
        if separate and epic_protocol:
            media_splits = ("train",) if split == "train" and config.epic_verified_frames else ()
            if not self.dense_rgb or config.epic_weak_grounding:
                raise ValueError("Separate VISOR needs EPIC RGB without weak links.")
            if config.target_annotations and not config.epic_verified_frames:
                raise ValueError("EPIC targets require a verified JPEG to MP4 mapping")
        video_files = {}
        if root is None:
            media_splits = ()
        for media_split in media_splits:
            for video, files in _video_files(root, media_split).items():
                if video in video_files:
                    raise ValueError(f"VISOR video {video} appears in multiple media splits.")
                video_files[video] = media_split, files
        if not video_files and not self.dense_rgb:
            raise FileNotFoundError(
                f"No extracted VISOR RGB folders below {root}. Expected "
                "GroundTruth-SparseAnnotations/rgb_frames/<split>/<participant>/[<video>/]*.jpg."
            )
        self.image_size = tuple(config.image_size) if config.image_size is not None else None
        self.windows: list[_Observation] = []
        self.action_labels: set[str] = set()
        self.noun_labels: set[str] = set()
        self.coverage = {"rgb_videos": len(video_files)}
        epic = Path(config.epic_annotations).expanduser()
        fps = {row["video_id"]: float(row["fps"]) for row in _csv(epic / "EPIC_100_video_info.csv")}
        mapping = (
            json.loads((root / "frame_mapping.json").read_text(encoding="utf-8"))
            if epic_protocol and root is not None and not separate
            else {}
        )
        if separate and epic_protocol and split == "train" and config.epic_verified_frames:
            approved = json.loads(Path(config.epic_verified_frames).expanduser().read_text())
            mapping = {}
            for vid, pairs in approved.items():
                known = {f.name for f in video_files.get(vid, (None, []))[1]}
                if (
                    not isinstance(pairs, dict)
                    or set(pairs) - known
                    or any(type(i) is not int or i < 1 for i in pairs.values())
                    or len(set(pairs.values())) != len(pairs)
                ):
                    raise ValueError(f"Invalid verified JPEG to one-based MP4 mapping for {vid}")
                mapping[vid] = {name: f"frame_{number:010}.jpg" for name, number in pairs.items()}
        actions = defaultdict(list)
        if epic_protocol:
            if not all(
                math.isfinite(value) and value > 0
                for value in (config.epic_gap_sec, config.epic_lookback_sec)
            ):
                raise ValueError("The EPIC gap and lookback must be positive and finite.")
            csv_split = {"val": "validation", "test": "test_timestamps"}.get(split, split)
            for row in _csv(epic / f"EPIC_100_{csv_split}.csv"):
                actions[row["video_id"]].append(row)
            self.coverage["official_actions"] = sum(map(len, actions.values()))
            available = video_files.keys() & actions.keys()
            if self.dense_rgb:
                period = config.epic_sample_period_sec
                if not math.isfinite(period) or period <= 0 or config.frame_stride != 1:
                    raise ValueError("EPIC RGB needs a positive finite period and frame_stride=1.")
                if (config.frames_per_window - 1) * period > config.epic_lookback_sec:
                    raise ValueError("Increase epic_lookback_sec to fit the EPIC RGB time grid.")
                rgb_root = Path(config.epic_rgb_root).expanduser()
                rgb_folders = _epic_rgb_folders(rgb_root, actions)
                if not rgb_folders:
                    raise FileNotFoundError(
                        f"No {split} EPIC RGB folders or original MP4s below {rgb_root}."
                    )
                available = set(rgb_folders)
                if split == "train" and config.epic_use_visor_train_only:
                    if root is None:
                        raise ValueError("Set VISOR root for joint EPIC/VISOR training.")
                    available.intersection_update(video_files)
                self.coverage.update(
                    rgb_videos=len(rgb_folders),
                    insufficient_history=0,
                    missing_rgb_windows=0,
                )
            selected = sequence_ids or sorted(available)
            if missing := set(selected) - actions.keys():
                raise ValueError(
                    f"Videos outside the official EPIC {split} split: {sorted(missing)}"
                )
            if missing := set(selected) - available:
                raise ValueError(f"Missing or excluded RGB for {split} videos: {sorted(missing)}")
            self.coverage["actions_on_selected_rgb_videos"] = sum(
                len(actions[video]) for video in selected
            )
        else:
            selected = sequence_ids or list(video_files)
            if separate and split in ("train", "val"):
                own = "train" if split == "train" else "validation"
                allowed = {r["video_id"] for r in _csv(epic / f"EPIC_100_{own}.csv")}
                for other in {"train", "validation", "test_timestamps"} - {own}:
                    allowed.difference_update(
                        r["video_id"] for r in _csv(epic / f"EPIC_100_{other}.csv")
                    )
                selected = sorted(set(selected) & allowed)
            elif config.hold_out_epic_eval and split != "test":
                held_out = {
                    row["video_id"]
                    for csv_split in ("validation", "test_timestamps")
                    for row in _csv(epic / f"EPIC_100_{csv_split}.csv")
                }
                if sequence_ids and (overlap := held_out.intersection(sequence_ids)):
                    raise ValueError(f"Requested VISOR IDs held out for EPIC: {sorted(overlap)}")
                selected = [video for video in selected if video not in held_out]

        links = (
            read_links(config.target_annotations)
            if epic_protocol and (not separate or split == "train")
            else {}
        )
        if (
            separate
            and epic_protocol
            and split == "train"
            and config.target_annotations
            and not links
        ):
            raise ValueError("Empty EPIC target links file")
        if links:
            split_ids = {row["narration_id"] for rows in actions.values() for row in rows}
        weak = epic_protocol and split == "train" and config.epic_weak_grounding
        self.category_count = 0
        self.category_names = defaultdict(set)
        self.grounded = epic_protocol and (
            config.epic_weak_grounding or config.target_annotations is not None
        )
        for video in selected:
            if video not in video_files and not self.dense_rgb:
                raise ValueError(f"Extracted VISOR RGB missing for {split} video {video!r}.")
            media_split, files = video_files.get(video, (None, None))
            path = (
                root / "GroundTruth-SparseAnnotations/annotations" / media_split / f"{video}.json"
                if files is not None
                else None
            )
            if not self.dense_rgb and not path.exists() and media_split != "test":
                if sequence_ids:
                    raise FileNotFoundError(f"VISOR annotation missing for {video}: {path}")
                continue
            rate = fps.get(video)
            if rate is None or not math.isfinite(rate) or rate <= 0:
                raise ValueError(f"No valid FPS in EPIC-100 video metadata for {video!r}.")
            images = (
                _visor_images(files, mapping.get(video, {}) if epic_protocol else None)
                if files is not None
                else {}
            )
            if self.dense_rgb:
                windows = _epic_rgb_windows(
                    actions[video],
                    rgb_folders[video],
                    rate,
                    config,
                    images,
                    self.coverage,
                )
            else:
                frames = [
                    _Frame(index, (index - 1) / rate, image, image)
                    for index, image in sorted(images.items())
                ]
                if epic_protocol:
                    windows = _epic_windows(
                        actions[video],
                        frames,
                        config.frames_per_window,
                        config.frame_stride,
                        config.epic_gap_sec,
                        config.epic_lookback_sec,
                    )
                else:
                    span = (config.frames_per_window - 1) * config.frame_stride + 1
                    windows = (
                        (
                            frames[start : start + span : config.frame_stride],
                            None,
                            "",
                            None,
                        )
                        for start in range(0, len(frames) - span + 1, config.window_stride)
                    )
            windows = list(windows)
            if not windows:
                continue
            objects = (
                {
                    row["image"]["name"]: row["annotations"]
                    for row in json.loads(path.read_text(encoding="utf-8"))["video_annotations"]
                }
                if path is not None and path.exists()
                else {}
            )
            if config.visor_auto_categories and split == "train":
                for items in objects.values():
                    for obj in items:
                        cid = int(obj["class_id"])
                        self.category_count = max(self.category_count, cid + 1)
                        label = " ".join(str(obj.get("name") or "").casefold().split())
                        if label and cid >= 0:
                            self.category_names[cid].add(label)
            names = (
                {
                    row["narration_id"]: (row.get("noun") or "").strip().casefold()
                    for row in actions[video]
                }
                if weak
                else {}
            )
            for frames, event, uid, protocol_cutoff in windows:
                if (
                    separate
                    and not epic_protocol
                    and not all(objects.get(f.path.name) for f in frames)
                ):
                    continue
                window = _Observation(video, objects, frames, event, uid, protocol_cutoff)
                if uid in links or names.get(uid):
                    grounding = resolve_grounding(window, links.get(uid), names.get(uid))
                    window = _Observation(
                        video, objects, frames, event, uid, protocol_cutoff, grounding
                    )
                self.windows.append(window)
                if event is not None:
                    self.action_labels.add(event.label.casefold())
                    if event.noun:
                        self.noun_labels.add(event.noun)
        if links:
            skipped = (links.keys() & split_ids) - {w.narration_id for w in self.windows}
            self.coverage["links_outside_windows"] = len(skipped)
            if separate:
                missing = links.keys() - {w.narration_id for w in self.windows}
                if missing:
                    raise ValueError(
                        f"Target links outside selected EPIC training windows: {sorted(missing)[:5]}"
                    )
        self.retry_permits = {}
        retry = os.environ.get("E3A_EPIC_RETRY_REPORT")
        if retry and epic_protocol and split in ("train", "val"):
            if not self.frame_root or os.environ.get("E3A_EPIC_STRICT") != "1":
                raise ValueError("Retry subset requires E3A_EPIC_FRAMES and E3A_EPIC_STRICT=1")
            if (config.frames_per_window, config.epic_sample_period_sec, config.epic_gap_sec) != (
                8,
                0.5,
                1.0,
            ):
                raise ValueError("Retry subset requires the original V3.1 observation schedule")
            self.windows, self.retry_permits, excluded = filter_retry_windows(
                self.windows, self.frame_root, self.image_size, self.frame_quality, retry
            )
            self.coverage.update(excluded)
            print(f"EPIC subset {split}: kept={len(self.windows)} {excluded}", flush=True)
        if not self.windows:
            raise ValueError(
                f"No usable {config.source} {split} windows. Check RGB and annotation coverage."
            )
        self.coverage.update(
            windows=len(self.windows),
            usable_videos=len({w.video for w in self.windows}),
        )
        if separate and not epic_protocol:
            self.coverage["annotated_frame_occurrences"] = sum(len(w.frames) for w in self.windows)
        if epic_protocol:
            self.coverage.update(_epic_coverage(self.windows))
            if self.grounded:
                self.coverage.update(
                    verified_targets=sum(
                        w.grounding.target > 0 and not w.grounding.weak for w in self.windows
                    ),
                    weak_targets=sum(w.grounding.weak for w in self.windows),
                    verified_absent_hands=sum(len(w.grounding.absent) for w in self.windows),
                    exhaustive_object_frames=sum(
                        w.grounding.exhaustive_objects for w in self.windows
                    ),
                )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        window = self.windows[index]
        rgbs, instances, semantics, available, contacts = [], [], [], [], []
        offset = 0
        hand_ids = []
        media = window.frames[0].path
        decoded = None
        if media.suffix.lower() == ".mp4":
            # The official index starts at one, OpenCV video positions at zero.
            indices = [frame.index - 1 for frame in window.frames]

            def decode():
                rgb, fit = read_frames_with_layout(
                    media,
                    indices,
                    self.image_size,
                    **({"check_epic": True} if self.frame_root else {}),
                )
                return rgb, np.asarray(fit.source)

            try:
                if self.frame_root:
                    try:
                        decoded, original = read_window(
                            self.frame_root,
                            media,
                            self.image_size,
                            self.frame_quality,
                            indices,
                            permit=self.retry_permits.get(media),
                        )
                    except (OSError, ValueError, TypeError, IndexError, KeyError, cv2.error) as err:
                        if os.environ.get("E3A_EPIC_STRICT") == "1":
                            raise RuntimeError(f"Invalid offline window {media} {indices}") from err
                        warnings.warn(
                            f"Offline EPIC miss for {media.stem}: {err}. Using checked MP4.",
                            stacklevel=2,
                        )
                        decoded, original = decode()
                else:
                    decoded, original = cached_arrays(
                        "epic", [media], (indices, self.image_size), decode
                    )
                layout = Letterbox(tuple(map(int, original)), self.image_size or decoded.shape[1:3])
            except (OSError, cv2.error):
                # Reopen and start earlier in case the original seek landed on a bad GOP.
                try:
                    decoded, layout = read_frames_with_layout(
                        media,
                        indices,
                        self.image_size,
                        preroll=120,
                        check_epic=bool(self.frame_root),
                    )
                except (OSError, cv2.error) as exc:
                    if not self.skip_bad_rgb or not media.is_file():
                        raise
                    return {
                        "_decode_error": {
                            "video": str(media),
                            "sample": window.narration_id,
                            "frames": indices,
                            "error": str(exc),
                        }
                    }
        instance_names = {}
        for position, frame in enumerate(window.frames):
            if decoded is None:
                image = cv2.imread(str(frame.path), cv2.IMREAD_COLOR)
                if image is None:
                    raise OSError(f"Could not decode RGB: {frame.path}")
                source = image.shape[:2]
                size = self.image_size or source
                layout = Letterbox(source, size)
                image = layout.transform(image)
                rgbs.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                size = decoded.shape[1:3]
                rgbs.append(decoded[position])
            annotation_image = frame.visor_image
            objects = window.objects.get(annotation_image.name) if annotation_image else None
            available.append(objects is not None)
            if objects is None:
                ids = semantic = np.full(size, -1, dtype=np.int32)
                contacts.append(())
                hand_ids.append([-1, -1])
            else:
                if self.dense_rgb:
                    # Polygons use the VISOR image grid, which can differ from the EPIC JPEG.
                    with Image.open(annotation_image) as annotated:
                        source = (annotated.height, annotated.width)
                ids, semantic = _labels(objects, layout.content, source)
                ids, semantic = layout.pad(ids, -1), layout.pad(semantic, -1)
                ignored = []
                hand_ids.append(_hand_ids(objects, offset, self.exhaustive_hands, ignore=ignored))
                ids[ids > 0] += offset
                if self.separate_hands and ignored:
                    # Never train a generic object slot on a hand of uncertain side.
                    uncertain = np.isin(ids, ignored)
                    ids[uncertain] = semantic[uncertain] = -1
                contacts.append(tuple(_contacts(objects, offset)))
                instance_names.update(
                    {
                        i: " ".join(str(obj.get("name") or "").casefold().split())
                        for i, obj in enumerate(objects, offset + 1)
                    }
                )
                offset += len(objects)
            instances.append(ids)
            semantics.append(semantic)
        masks = torch.from_numpy(np.stack(instances))
        timestamps = torch.tensor([frame.timestamp for frame in window.frames], dtype=torch.float64)
        sample = {
            "sequence_id": window.video,
            "rgb": torch.from_numpy(np.stack(rgbs)).permute(0, 3, 1, 2).float().div_(255),
            "frame_indices": torch.tensor([frame.index for frame in window.frames]),
            "frame_timestamps_sec": timestamps,
            "cutoff_sec": timestamps[-1],
            "annotations": {
                "instance_map": masks,
                "hand_instance_ids": torch.tensor(hand_ids),
                "semantic_map": torch.from_numpy(np.stack(semantics)),
                "instance_names": instance_names,
                "pixel_valid": masks >= 0,
                "mask_available": torch.tensor(available),
                "frame_local_instances": torch.tensor(True),
                "track_ids_verified": torch.tensor(False),
                "contacts": contacts,
                "action_segments": (window.event,) if window.event is not None else None,
                "action_coverage_end_sec": torch.tensor(0.0),
            },
        }
        if self.grounded:
            g = window.grounding
            labels = sample["annotations"]
            for side in g.absent:
                if hand_ids[g.frame][side] > 0:
                    raise ValueError(f"Contradictory hand absence for {window.narration_id}")
                labels["hand_instance_ids"][g.frame, side] = 0
            exhaustive = torch.zeros(len(available), dtype=torch.bool)
            if g.exhaustive_objects:
                exhaustive[g.frame] = True
            target = g.target
            if target > 0 and not (masks[g.frame] == target).any():
                if not g.weak:
                    raise ValueError(f"Verified target has no valid pixels: {window.narration_id}")
                target = -1
            labels.update(
                grounding_id=torch.tensor(target),
                weak_grounding=torch.tensor(g.weak),
                exhaustive_objects=exhaustive,
            )
        if window.protocol_cutoff is not None:
            sample.update(
                sample_id=window.narration_id,
                protocol_cutoff_sec=window.protocol_cutoff,
            )
        return sample
