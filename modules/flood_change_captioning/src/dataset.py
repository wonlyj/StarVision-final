"""R0 manifest construction for RSCC flood caption samples."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from modules.flood_change_captioning.src.caption_audit import audit_caption


_PART_SUFFIX = re.compile(r"(?:[_-]part\d+)$", flags=re.IGNORECASE)
_XBD_PART_BOXES = (
    (0, 0, 512, 512),
    (512, 0, 1024, 512),
    (0, 512, 512, 1024),
    (512, 512, 1024, 1024),
)


@dataclass(frozen=True)
class ManifestRecord:
    sample_id: str
    source_dataset: str
    source_split: str
    event_id: str
    scene_group_id: str
    image_t1: str
    image_t2: str
    caption: str
    caption_language: str
    split: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class RSCCAuditResult:
    accepted: tuple[ManifestRecord, ...]
    quarantine: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class _ResolvedImage:
    path: Path
    source_split: str
    logical_path: str


def derive_xbd_scene_parts(
    pre_image: Path,
    post_image: Path,
    *,
    output_dir: Path,
) -> tuple[tuple[Path, Path], ...]:
    """Derive the four verified xBD 512px quadrants from one 1024px image pair."""
    from PIL import Image, ImageChops

    pre_image, post_image, output_dir = Path(pre_image), Path(post_image), Path(output_dir)
    pre_stem = _xbd_scene_stem(pre_image.name, "pre")
    post_stem = _xbd_scene_stem(post_image.name, "post")
    if pre_stem != post_stem:
        raise ValueError("xBD pre/post image stems must identify the same scene")
    with Image.open(pre_image) as opened_pre, Image.open(post_image) as opened_post:
        pre, post = opened_pre.convert("RGB"), opened_post.convert("RGB")
    if pre.size != (1024, 1024) or post.size != (1024, 1024):
        raise ValueError("xBD source images must both be 1024x1024")
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[Path, Path]] = []
    for index, box in enumerate(_XBD_PART_BOXES, start=1):
        pre_part = output_dir / f"{pre_stem}_pre_disaster_part{index}.png"
        post_part = output_dir / f"{post_stem}_post_disaster_part{index}.png"
        _write_or_validate_png(pre.crop(box), pre_part, image_module=Image, difference_module=ImageChops)
        _write_or_validate_png(post.crop(box), post_part, image_module=Image, difference_module=ImageChops)
        pairs.append((pre_part, post_part))
    return tuple(pairs)


def validate_xbd_part_reference(raw_images_dir: Path, reference_parts_dir: Path) -> int:
    """Prove that the fixed xBD part order matches official reference parts exactly."""
    from PIL import Image, ImageChops

    raw_images_dir, reference_parts_dir = Path(raw_images_dir), Path(reference_parts_dir)
    validated_scenes = 0
    for pre_image in sorted(raw_images_dir.glob("midwest-flooding_*_pre_disaster.png")):
        post_image = pre_image.with_name(pre_image.name.replace("_pre_disaster.png", "_post_disaster.png"))
        if not post_image.is_file():
            raise ValueError(f"missing post-disaster reference source for: {pre_image.name}")
        with Image.open(pre_image) as opened_pre, Image.open(post_image) as opened_post:
            source_images = ((opened_pre.convert("RGB"), _xbd_scene_stem(pre_image.name, "pre"), "pre"),
                             (opened_post.convert("RGB"), _xbd_scene_stem(post_image.name, "post"), "post"))
            for source_image, scene_stem, phase in source_images:
                if source_image.size != (1024, 1024):
                    raise ValueError(f"reference source image must be 1024x1024: {scene_stem}_{phase}")
                for index, box in enumerate(_XBD_PART_BOXES, start=1):
                    part = reference_parts_dir / f"{scene_stem}_{phase}_disaster_part{index}.png"
                    if not part.is_file():
                        raise ValueError(f"missing official reference part: {part.name}")
                    with Image.open(part) as opened_part:
                        if ImageChops.difference(source_image.crop(box), opened_part.convert("RGB")).getbbox() is not None:
                            raise ValueError(f"official reference part does not match fixed crop: {part.name}")
        validated_scenes += 1
    if validated_scenes == 0:
        raise ValueError("no midwest-flooding reference source pairs found")
    return validated_scenes


def _xbd_scene_stem(name: str, phase: str) -> str:
    suffix = f"_{phase}_disaster.png"
    if not name.lower().endswith(suffix):
        raise ValueError(f"xBD {phase} image must end with '{suffix}'")
    return name[:-len(suffix)]


def _write_or_validate_png(image: object, destination: Path, *, image_module: object, difference_module: object) -> None:
    if destination.exists():
        with image_module.open(destination) as existing:
            if difference_module.difference(existing.convert("RGB"), image).getbbox() is None:
                return
        raise ValueError(f"derived part already exists with different pixels: {destination}")
    temporary = destination.with_suffix(".tmp.png")
    image.save(temporary, format="PNG")
    temporary.replace(destination)


def scene_group_id(event_id: str, sample_stem: str) -> str:
    """Keep every xBD part crop from one source scene together."""
    normalized = _PART_SUFFIX.sub("", str(sample_stem).strip())
    if not event_id or not normalized:
        raise ValueError("event_id and sample_stem are required")
    return f"{event_id}:{normalized}"


def build_manifest_records(
    source_rows: Iterable[Mapping[str, Any]],
    *,
    data_root: Path,
) -> list[ManifestRecord]:
    """Build records from RSCC rows, never from xBD damage label fields."""
    root = data_root.expanduser().resolve()
    records: list[ManifestRecord] = []
    seen: set[str] = set()
    for row in source_rows:
        caption = row.get("change_caption")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("RSCC row requires a non-empty change_caption")
        source = str(row.get("source_dataset", "")).strip()
        event = str(row.get("event_id", "")).strip()
        source_split = str(row.get("source_split", "")).strip()
        stem = str(row.get("sample_stem", "")).strip()
        if not all((source, event, source_split, stem)):
            raise ValueError("source_dataset, event_id, source_split, and sample_stem are required")
        sample_id = (
            f"{source.lower()}:{event}:{source_split}:{stem}"
            if source.lower() == "xbd"
            else f"{source.lower()}:{event}:{stem}"
        )
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id '{sample_id}'")
        seen.add(sample_id)
        records.append(
            ManifestRecord(
                sample_id=sample_id,
                source_dataset=source,
                source_split=source_split,
                event_id=event,
                scene_group_id=scene_group_id(
                    event if source.lower() != "xbd" else f"{event}:{source_split}",
                    stem,
                ),
                image_t1=_relative_path(row.get("image_t1"), root, "image_t1"),
                image_t2=_relative_path(row.get("image_t2"), root, "image_t2"),
                caption=caption.strip(),
                caption_language="en",
                split=_initial_split(source, source_split),
            )
        )
    return sorted(records, key=lambda record: record.sample_id)


def _relative_path(value: object, root: Path, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is required")
    path = Path(value)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError(f"{field} must be under DATA_ROOT") from error
    if ".." in path.parts:
        raise ValueError(f"{field} must be a DATA_ROOT-relative path")
    return path.as_posix()


def _initial_split(source_dataset: str, source_split: str) -> str:
    if source_dataset.lower() != "xbd":
        return "unassigned"
    normalized = source_split.lower()
    if normalized == "train":
        return "train"
    if normalized == "tier3":
        return "dev"
    if normalized in {"hold", "test"}:
        return "test"
    return "unassigned"


def training_preflight(
    records: Iterable[ManifestRecord],
    *,
    min_train_total: int = 2_000,
    min_train_per_source: int | None = None,
    min_eval_per_source: int | None = None,
) -> dict[str, object]:
    """Report the R0 counts that must be satisfied before any training begins."""
    required_sources = ("EBD", "xBD")
    default_minimums = {
        "EBD": {"train": 300, "eval": 100},
        "xBD": {"train": 150, "eval": 50},
    }
    minimums = {
        source: {
            "train": min_train_per_source if min_train_per_source is not None else default_minimums[source]["train"],
            "eval": min_eval_per_source if min_eval_per_source is not None else default_minimums[source]["eval"],
        }
        for source in required_sources
    }
    source_counts: dict[str, dict[str, int]] = {
        source: {"train": 0, "dev": 0, "test": 0, "unassigned": 0}
        for source in required_sources
    }
    failures: list[str] = []
    materialized = list(records)
    for record in materialized:
        counts = source_counts.setdefault(record.source_dataset, {"train": 0, "dev": 0, "test": 0, "unassigned": 0})
        counts[record.split] = counts.get(record.split, 0) + 1
        if not record.caption.strip():
            failures.append("null_caption")
    if any(counts["unassigned"] for counts in source_counts.values()):
        failures.append("unassigned_split")
    train_total = sum(counts["train"] for counts in source_counts.values())
    if train_total < min_train_total:
        failures.append("insufficient_train_total")
    for source, counts in source_counts.items():
        if sum(counts.values()) == 0 and source in required_sources:
            failures.append(f"missing_required_source:{source}")
        source_minimums = minimums.get(source, {"train": 0, "eval": 0})
        if counts["train"] < source_minimums["train"]:
            failures.append(f"insufficient_train_source:{source}")
        if counts["dev"] < source_minimums["eval"] or counts["test"] < source_minimums["eval"]:
            failures.append(f"insufficient_eval_source:{source}")
    return {
        "source_counts": source_counts,
        "train_total": train_total,
        "minimums": minimums,
        "ready": not failures,
        "failures": sorted(set(failures)),
    }


def freeze_splits(
    records: Iterable[ManifestRecord],
    *,
    seed: int,
    duplicate_clusters: Mapping[str, str] | None = None,
) -> list[ManifestRecord]:
    """Freeze scene/caption-connected groups, preserving xBD official identities."""
    rows = list(records)
    parent = {record.sample_id: record.sample_id for record in rows}

    def find(item: str) -> str:
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    scene_anchor: dict[str, str] = {}
    caption_anchor: dict[str, str] = {}
    image_anchor: dict[str, str] = {}
    for record in rows:
        groups = [(record.scene_group_id, scene_anchor)]
        if record.source_dataset.lower() != "xbd":
            groups.append((_caption_cluster(record.caption), caption_anchor))
        for key, anchor in groups:
            if key in anchor:
                union(record.sample_id, anchor[key])
            else:
                anchor[key] = record.sample_id
        duplicate_cluster = (duplicate_clusters or {}).get(record.sample_id)
        if duplicate_cluster:
            if duplicate_cluster in image_anchor:
                union(record.sample_id, image_anchor[duplicate_cluster])
            else:
                image_anchor[duplicate_cluster] = record.sample_id

    official: dict[str, str] = {}
    for record in rows:
        if record.source_dataset.lower() == "xbd" and record.split != "unassigned":
            component = find(record.sample_id)
            previous = official.setdefault(component, record.split)
            if previous != record.split:
                raise ValueError(f"official xBD split conflict in duplicate component {component}")
    has_xbd_train = any(record.source_dataset.lower() == "xbd" and record.split == "train" for record in rows)
    has_xbd_dev = any(record.source_dataset.lower() == "xbd" and record.split == "dev" for record in rows)
    use_xbd_train_fallback = has_xbd_train and not has_xbd_dev
    assignments: dict[str, str] = {}
    for record in sorted(rows, key=lambda item: item.sample_id):
        component = find(record.sample_id)
        if component not in assignments:
            official_split = official.get(component)
            assignments[component] = (
                _xbd_train_fallback_split(component, seed)
                if use_xbd_train_fallback and official_split == "train"
                else official_split or _ebd_split(component, seed)
            )
    return [
        ManifestRecord(**{**record.to_dict(), "split": assignments[find(record.sample_id)]})
        for record in rows
    ]


def _caption_cluster(caption: str) -> str:
    normalized = " ".join(caption.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _ebd_split(component: str, seed: int) -> str:
    bucket = int(hashlib.sha256(f"{seed}:{component}".encode("utf-8")).hexdigest(), 16) % 100
    return "train" if bucket < 80 else "dev" if bucket < 90 else "test"


def _xbd_train_fallback_split(component: str, seed: int) -> str:
    """Freeze the flat RSCC xBD corpus by scene when no official split is present."""
    bucket = int(hashlib.sha256(f"xbd-tier3-fallback:{seed}:{component}".encode("utf-8")).hexdigest(), 16) % 100
    return "train" if bucket < 80 else "dev" if bucket < 90 else "test"


def audit_rscc_flood_jsonl(
    source_path: Path,
    *,
    data_root: Path,
    xbd_root: Path | None,
    derived_xbd_root: Path | None = None,
) -> RSCCAuditResult:
    """Read only the two allowed RSCC flood events and quarantine every invalid row."""
    root = data_root.resolve()
    normalized: list[dict[str, object]] = []
    quarantine: list[dict[str, str]] = []
    with source_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                quarantine.append({"line": str(line_number), "reason": "invalid_json"})
                continue
            pre, post = str(row.get("pre_image", "")), str(row.get("post_image", ""))
            event, source, split = _event_source_split(pre)
            if event is None:
                continue
            audit = audit_caption(row.get("change_caption"))
            if not audit.accepted:
                quarantine.append({"line": str(line_number), "reason": ",".join(audit.reasons)})
                continue
            local_pre = _map_rscc_path(pre, root, xbd_root, derived_xbd_root)
            local_post = _map_rscc_path(post, root, xbd_root, derived_xbd_root)
            if local_pre is None or local_post is None:
                quarantine.append({"line": str(line_number), "reason": "image_path_unresolved"})
                continue
            if not local_pre.path.is_file() or not local_post.path.is_file():
                quarantine.append({"line": str(line_number), "reason": "image_path_unresolved"})
                continue
            if source == "xBD" and local_pre.source_split != local_post.source_split:
                quarantine.append({"line": str(line_number), "reason": "image_split_mismatch"})
                continue
            normalized.append({
                "source_dataset": source,
                "event_id": event,
                "source_split": local_pre.source_split if source == "xBD" else split,
                "sample_stem": Path(pre).stem.replace("_pre_disaster", ""),
                "image_t1": local_pre.logical_path,
                "image_t2": local_post.logical_path,
                "change_caption": audit.original_caption,
            })
    return RSCCAuditResult(tuple(build_manifest_records(normalized, data_root=root)), tuple(quarantine))


def _event_source_split(pre_image: str) -> tuple[str | None, str, str]:
    lowered = pre_image.lower()
    if "/ebd/pakistan-flooding/" in lowered:
        return "PAKISTAN-FLOODING", "EBD", "raw"
    if "/xbd/images-w512-h512/midwest-flooding/" in lowered:
        return "midwest-flooding", "xBD", "unassigned"
    return None, "", ""


def _map_rscc_path(
    source: str,
    data_root: Path,
    xbd_root: Path | None,
    derived_xbd_root: Path | None,
) -> _ResolvedImage | None:
    name = Path(source).name
    if "/EBD/PAKISTAN-FLOODING/images/" in source:
        path = data_root / "EBD" / "EBD" / "PAKISTAN-FLOODING" / "images" / name
        return _ResolvedImage(path, "raw", path.relative_to(data_root).as_posix())
    if "/xbd/images-w512-h512/midwest-flooding/" in source:
        candidates: list[_ResolvedImage] = []
        if derived_xbd_root is not None:
            for source_split in ("train", "tier3", "hold", "test"):
                candidate = derived_xbd_root / source_split / "images-w512-h512" / "midwest-flooding" / name
                candidates.append(_ResolvedImage(
                    candidate, source_split, f"xBD/{source_split}/images-w512-h512/midwest-flooding/{name}",
                ))
        if xbd_root is not None:
            candidates.extend((
                _ResolvedImage(
                    xbd_root / "images-w512-h512" / "midwest-flooding" / "images" / name,
                    "unassigned", f"xBD/unassigned/images-w512-h512/midwest-flooding/{name}",
                ),
            ))
        for candidate in candidates:
            if candidate.path.is_file():
                return candidate
    return None
