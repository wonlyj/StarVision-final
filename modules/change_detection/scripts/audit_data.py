"""Audit change-detection split identity and LEVIR-MCI label integrity."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import argparse
import hashlib
import json
import sys

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit change_detection data splits")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--output")
    parser.add_argument("--apply-approved-exclusions")
    parser.add_argument("--exclusions-output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifests = {
            "train": Path(args.train_jsonl),
            "val": Path(args.val_jsonl),
            "test": Path(args.test_jsonl),
        }
        if args.apply_approved_exclusions:
            if not args.exclusions_output:
                raise ValueError(
                    "--exclusions-output is required with --apply-approved-exclusions"
                )
            controlled_manifest = json.loads(
                Path(args.apply_approved_exclusions)
                .expanduser()
                .resolve()
                .read_text(encoding="utf-8")
            )
            contract = controlled_manifest["dataset_contract"]
            apply_approved_train_exclusions(
                manifests,
                contract["approved_train_exclusions"],
                Path(args.exclusions_output),
                expected_source_samples=contract.get("expected_source_samples"),
                expected_prepared_samples=contract.get("expected_prepared_samples"),
            )
        report = audit_splits(manifests)
        if args.output:
            write_json(Path(args.output).expanduser().resolve(), report)
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def apply_approved_train_exclusions(
    manifests: Mapping[str, Path],
    approved_exclusions: Sequence[Mapping[str, str]],
    output: Path,
    *,
    expected_source_samples: Optional[Mapping[str, int]] = None,
    expected_prepared_samples: Optional[Mapping[str, int]] = None,
) -> dict[str, Any]:
    """Remove only pre-approved train duplicates while preserving val/test."""
    required_splits = {"train", "val", "test"}
    if set(manifests) != required_splits:
        raise ValueError("approved exclusions require train, val and test manifests")

    paths = {
        split: Path(path).expanduser().resolve()
        for split, path in manifests.items()
    }
    raw_rows = {split: _load_raw_rows(path) for split, path in paths.items()}
    resolved_rows = {
        split: {row["id"]: row for row in load_manifest(path)}
        for split, path in paths.items()
    }
    source_counts = {split: len(rows) for split, rows in raw_rows.items()}
    _verify_expected_counts(source_counts, expected_source_samples, "source")

    train_ids_to_remove: set[str] = set()
    exclusions = []
    for approved in approved_exclusions:
        train_id = str(approved.get("train_id", "")).strip()
        protected_split = str(approved.get("protected_split", "")).strip()
        protected_id = str(approved.get("protected_id", "")).strip()
        expected_identity = str(approved.get("content_sha256", "")).strip().lower()
        if (
            not train_id
            or protected_split not in {"val", "test"}
            or not protected_id
            or len(expected_identity) != 64
            or any(character not in "0123456789abcdef" for character in expected_identity)
        ):
            raise ValueError("invalid approved train exclusion entry")
        if train_id in train_ids_to_remove:
            raise ValueError(f"duplicate approved train exclusion: {train_id}")
        try:
            train_row = resolved_rows["train"][train_id]
            protected_row = resolved_rows[protected_split][protected_id]
        except KeyError as exc:
            raise ValueError(f"approved split exclusion ID not found: {exc.args[0]}") from exc
        train_identity = _row_content_identity(train_row)
        protected_identity = _row_content_identity(protected_row)
        if train_identity != protected_identity:
            raise ValueError(
                "approved split exclusion content mismatch: "
                f"{train_id} != {protected_split}/{protected_id}"
            )
        if train_identity != expected_identity:
            raise ValueError(
                "approved content SHA256 mismatch: "
                f"{train_id} expected {expected_identity}, got {train_identity}"
            )
        train_ids_to_remove.add(train_id)
        exclusions.append({
            "train_id": train_id,
            "protected_split": protected_split,
            "protected_id": protected_id,
            "content_sha256": expected_identity,
        })

    filtered_train = [
        row for row in raw_rows["train"]
        if str(row["id"]) not in train_ids_to_remove
    ]
    prepared_counts = {
        "train": len(filtered_train),
        "val": source_counts["val"],
        "test": source_counts["test"],
    }
    _verify_expected_counts(prepared_counts, expected_prepared_samples, "prepared")

    train_path = paths["train"]
    temporary = train_path.with_name(f".{train_path.name}.decontaminated.tmp")
    _write_manifest_rows(temporary, filtered_train)
    try:
        audit_splits({"train": temporary, "val": paths["val"], "test": paths["test"]})
        before_sha256 = file_sha256(train_path)
        temporary.replace(train_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    report = {
        "action": "apply_approved_train_exclusions",
        "status": "pass",
        "policy": "preserve_val_and_test_remove_approved_train_duplicates",
        "source_samples": source_counts,
        "prepared_samples": prepared_counts,
        "removed_train_samples": len(exclusions),
        "train_manifest_sha256_before": before_sha256,
        "train_manifest_sha256_after": file_sha256(train_path),
        "val_manifest_sha256": file_sha256(paths["val"]),
        "test_manifest_sha256": file_sha256(paths["test"]),
        "exclusions": exclusions,
    }
    write_json(Path(output).expanduser().resolve(), report)
    return report


def _load_raw_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"empty split manifest: {path}")
    return rows


def _write_manifest_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _verify_expected_counts(
    actual: Mapping[str, int],
    expected: Optional[Mapping[str, int]],
    label: str,
) -> None:
    if expected is None:
        return
    normalized = {split: int(expected[split]) for split in ("train", "val", "test")}
    if dict(actual) != normalized:
        raise ValueError(
            f"{label} split sample count mismatch: expected {normalized}, got {dict(actual)}"
        )


def _row_content_identity(row: Mapping[str, str]) -> str:
    return combined_sha256(
        Path(row["image_t1"]),
        Path(row["image_t2"]),
        Path(row["mask"]),
    )


def audit_splits(manifests: Mapping[str, Path]) -> dict[str, Any]:
    """Validate split rows, files, labels, IDs, and content leakage."""
    if not manifests:
        raise ValueError("at least one split manifest is required")
    split_reports = {}
    split_ids: dict[str, set[str]] = {}
    split_content: dict[str, dict[str, str]] = {}
    for split, path_value in manifests.items():
        path = path_value.expanduser().resolve()
        rows = load_manifest(path)
        label_counts: Counter[int] = Counter()
        content_ids = {}
        ids = set()
        changed_pixels = total_pixels = 0
        for row in rows:
            sample_id = row["id"]
            ids.add(sample_id)
            arrays = load_label_values(Path(row["mask"]), sample_id)
            values, counts = np.unique(arrays, return_counts=True)
            label_counts.update({int(value): int(count) for value, count in zip(values, counts)})
            changed_pixels += int(np.count_nonzero(arrays))
            total_pixels += int(arrays.size)
            pair_identity = combined_sha256(
                Path(row["image_t1"]),
                Path(row["image_t2"]),
                Path(row["mask"]),
            )
            content_ids[pair_identity] = sample_id
        split_ids[split] = ids
        split_content[split] = content_ids
        split_reports[split] = {
            "manifest": str(path),
            "manifest_sha256": file_sha256(path),
            "samples": len(rows),
            "raw_label_pixels": {
                str(value): label_counts.get(value, 0) for value in (0, 128, 255)
            },
            "binary_change_ratio": changed_pixels / total_pixels if total_pixels else 0.0,
        }
    names = list(manifests)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            leaked_ids = sorted(split_ids[left] & split_ids[right])
            if leaked_ids:
                raise ValueError(
                    f"split ID leakage between {left} and {right}: {leaked_ids[:5]}"
                )
            leaked_content = sorted(set(split_content[left]) & set(split_content[right]))
            if leaked_content:
                example = split_content[left][leaked_content[0]]
                raise ValueError(
                    f"split content leakage between {left} and {right}: {example}"
                )
    return {"action": "audit_data", "module": "change_detection", "status": "pass", "splits": split_reports}


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}")
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        sample_id = str(raw.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"{path} row {line_number} must include id")
        if sample_id in seen:
            raise ValueError(f"duplicate id in {path}: {sample_id}")
        seen.add(sample_id)
        row = {"id": sample_id}
        for field in ("image_t1", "image_t2", "mask"):
            value = raw.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path} row {line_number} must include {field}")
            resolved = Path(value).expanduser()
            if not resolved.is_absolute():
                resolved = path.parent / resolved
            resolved = resolved.resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"{field} file not found: {resolved}")
            row[field] = str(resolved)
        rows.append(row)
    if not rows:
        raise ValueError(f"empty split manifest: {path}")
    return rows


def load_label_values(path: Path, sample_id: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        values = np.asarray(image.convert("L"), dtype=np.uint8)
    unknown = np.setdiff1d(np.unique(values), np.asarray([0, 128, 255], dtype=np.uint8))
    if unknown.size:
        raise ValueError(
            f"unsupported label values for {sample_id}: "
            + ", ".join(str(int(value)) for value in unknown)
        )
    return values


def combined_sha256(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
