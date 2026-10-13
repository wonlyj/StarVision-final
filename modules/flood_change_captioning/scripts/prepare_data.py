"""R0 RSCC manifest preparation CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

from modules.flood_change_captioning.src.caption_audit import AUDIT_VERSION
from modules.flood_change_captioning.src.dataset import (
    audit_rscc_flood_jsonl,
    build_manifest_records,
    freeze_splits,
    training_preflight,
)
from modules.flood_change_captioning.src.dedup import cluster_image_pairs
from modules.flood_change_captioning.src.run_state import mark_complete


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare flood captioning R0 manifest")
    parser.add_argument("--records", help="JSON array of normalized RSCC source rows")
    parser.add_argument("--rscc-jsonl", help="RSCC_qvq.jsonl to audit and match")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--xbd-root", help="root containing images-w512-h512")
    parser.add_argument("--derived-xbd-root", help="root containing validated derived xBD parts")
    parser.add_argument("--output", help="destination JSONL manifest")
    parser.add_argument("--seed", type=int, default=17, help="frozen EBD split seed")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps({"stage": "R0", "action": "prepare_data", "writes": False}))
        return 0
    if bool(args.records) == bool(args.rscc_jsonl) or not args.output:
        print("[prepare_data] exactly one of --records or --rscc-jsonl, plus --output, is required")
        return 2
    try:
        output = Path(args.output)
        audit = None
        if args.rscc_jsonl:
            audit = audit_rscc_flood_jsonl(
                Path(args.rscc_jsonl),
                data_root=Path(args.data_root),
                xbd_root=Path(args.xbd_root) if args.xbd_root else None,
                derived_xbd_root=Path(args.derived_xbd_root) if args.derived_xbd_root else None,
            )
            records = list(audit.accepted)
        else:
            rows = json.loads(Path(args.records).read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("records JSON must be an array")
            records = build_manifest_records(rows, data_root=Path(args.data_root))
        duplicate_clusters = _duplicate_clusters(
            records,
            data_root=Path(args.data_root),
            xbd_root=Path(args.xbd_root) if args.xbd_root else None,
            derived_xbd_root=Path(args.derived_xbd_root) if args.derived_xbd_root else None,
        ) if args.rscc_jsonl else {}
        hard_duplicate_clusters = _duplicate_clusters(
            records,
            data_root=Path(args.data_root),
            xbd_root=Path(args.xbd_root) if args.xbd_root else None,
            derived_xbd_root=Path(args.derived_xbd_root) if args.derived_xbd_root else None,
            include_near=False,
        ) if args.rscc_jsonl else {}
        records = freeze_splits(
            records,
            seed=args.seed,
            duplicate_clusters=hard_duplicate_clusters,
        )
        preflight = training_preflight(records)
        if args.rscc_jsonl:
            reasons: dict[str, int] = {}
            for item in audit.quarantine:
                reason = item["reason"]
                reasons[reason] = reasons.get(reason, 0) + 1
            output.parent.mkdir(parents=True, exist_ok=True)
            (output.parent / "accepted.jsonl").write_text(
                "".join(json.dumps(record.to_dict(), ensure_ascii=False) + "\n" for record in audit.accepted),
                encoding="utf-8",
            )
            (output.parent / "quarantine.jsonl").write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in audit.quarantine),
                encoding="utf-8",
            )
            (output.parent / "duplicate-clusters.json").write_text(
                json.dumps(_cluster_document(duplicate_clusters), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            (output.parent / "preflight.json").write_text(json.dumps({
                "accepted_count": len(audit.accepted),
                "quarantine_count": len(audit.quarantine),
                "quarantine_reasons": dict(sorted(reasons.items())),
                "preflight": preflight,
            }, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if not preflight["ready"]:
            print(json.dumps({"stage": "R0", "preflight": preflight}, ensure_ascii=False, sort_keys=True))
            return 2
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(json.dumps(record.to_dict(), ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        _write_frozen_r0_artifacts(output, records, duplicate_clusters, seed=args.seed)
        return 0
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"[prepare_data] {error}")
        return 2


def _duplicate_clusters(
    records: Sequence[object],
    *,
    data_root: Path,
    xbd_root: Path | None,
    derived_xbd_root: Path | None,
    include_near: bool = True,
) -> dict[str, str]:
    rows = []
    for record in records:
        rows.append({
            "sample_id": record.sample_id,
            "source_dataset": record.source_dataset,
            "image_t1": _physical_path(record.image_t1, data_root, xbd_root, derived_xbd_root),
            "image_t2": _physical_path(record.image_t2, data_root, xbd_root, derived_xbd_root),
        })
    return cluster_image_pairs(rows, include_near=include_near)


def _physical_path(logical_path: str, data_root: Path, xbd_root: Path | None, derived_xbd_root: Path | None) -> Path:
    path = Path(logical_path)
    if path.parts and path.parts[0] == "EBD":
        return data_root / path
    if len(path.parts) >= 3 and path.parts[0] == "xBD":
        source_split = path.parts[1]
        remainder = Path(*path.parts[2:])
        if source_split in {"train", "tier3", "hold"} and derived_xbd_root is not None:
            return derived_xbd_root / source_split / remainder
        if source_split == "test" and xbd_root is not None:
            if remainder.parts and remainder.parts[0] == "official-test-supplement":
                return xbd_root / remainder
            return xbd_root / "official-test-supplement" / remainder
    raise ValueError(f"cannot resolve logical image path for duplicate audit: {logical_path}")


def _cluster_document(assignments: dict[str, str]) -> dict[str, object]:
    clusters: dict[str, list[str]] = {}
    for sample_id, cluster_id in assignments.items():
        clusters.setdefault(cluster_id, []).append(sample_id)
    return {
        "method": "sha256-pair+average-hash-v1",
        "cluster_count": len(clusters),
        "clusters": {cluster_id: sorted(sample_ids) for cluster_id, sample_ids in sorted(clusters.items())},
    }


def _write_frozen_r0_artifacts(
    output: Path,
    records: Sequence[object],
    duplicate_clusters: dict[str, str],
    *,
    seed: int,
) -> None:
    preflight = training_preflight(records)
    split_summary = {
        "source_counts": preflight["source_counts"],
        "train_total": preflight["train_total"],
        "split_seed": seed,
        "duplicate_cluster_count": len(set(duplicate_clusters.values())),
    }
    manifest_bytes = output.read_bytes()
    identity = {
        "stage": "R0",
        "audit_version": AUDIT_VERSION,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "accepted_sha256": _sha256_file(output.parent / "accepted.jsonl"),
        "quarantine_sha256": _sha256_file(output.parent / "quarantine.jsonl"),
        "duplicate_clusters_sha256": _sha256_file(output.parent / "duplicate-clusters.json"),
        "record_count": len(records),
        "split_seed": seed,
    }
    (output.parent / "split-summary.json").write_text(
        json.dumps(split_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (output.parent / "dataset-identity.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    artifact_names = (
        "manifest.jsonl", "accepted.jsonl", "quarantine.jsonl", "duplicate-clusters.json",
        "preflight.json", "split-summary.json", "dataset-identity.json",
    )
    mark_complete(
        output.parent,
        {"stage": "R0", "dataset_identity_sha256": _sha256_file(output.parent / "dataset-identity.json")},
        {name: (output.parent / name).read_bytes() for name in artifact_names},
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
