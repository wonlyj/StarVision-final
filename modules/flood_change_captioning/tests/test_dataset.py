from pathlib import Path
import json

import pytest

from modules.flood_change_captioning.src.dataset import (
    build_manifest_records,
    ManifestRecord,
    audit_rscc_flood_jsonl,
    derive_xbd_scene_parts,
    freeze_splits,
    scene_group_id,
    training_preflight,
    validate_xbd_part_reference,
)


def test_xbd_part_variants_share_the_same_scene_group():
    assert scene_group_id("midwest-flooding", "hurricane-michael_0001_part1") == (
        "midwest-flooding:hurricane-michael_0001"
    )
    assert scene_group_id("midwest-flooding", "hurricane-michael_0001_part4") == (
        "midwest-flooding:hurricane-michael_0001"
    )


def test_manifest_uses_change_caption_and_never_converts_present_text_to_null(tmp_path: Path):
    records = build_manifest_records(
        [
            {
                "source_dataset": "xBD",
                "event_id": "midwest-flooding",
                "source_split": "train",
                "sample_stem": "scene_01_part1",
                "image_t1": "images/before.png",
                "image_t2": "images/after.png",
                "change_caption": "Floodwater has expanded across the road.",
            }
        ],
        data_root=tmp_path,
    )

    assert len(records) == 1
    assert records[0].caption == "Floodwater has expanded across the road."
    assert records[0].split == "train"
    assert not Path(records[0].image_t1).is_absolute()


def test_manifest_rejects_missing_or_wrong_caption_source(tmp_path: Path):
    with pytest.raises(ValueError, match="change_caption"):
        build_manifest_records(
            [
                {
                    "source_dataset": "xBD",
                    "event_id": "midwest-flooding",
                    "source_split": "train",
                    "sample_stem": "scene_01_part1",
                    "image_t1": "images/before.png",
                    "image_t2": "images/after.png",
                    "damage_label": "minor-damage",
                }
            ],
            data_root=tmp_path,
        )


def test_preflight_reports_per_source_counts_and_rejects_insufficient_training_data(tmp_path: Path):
    records = build_manifest_records(
        [
            {
                "source_dataset": "EBD", "event_id": "PAKISTAN-FLOODING", "source_split": "train",
                "sample_stem": "a", "image_t1": "a1.png", "image_t2": "a2.png",
                "change_caption": "Floodwater expanded across the road.",
            },
            {
                "source_dataset": "xBD", "event_id": "midwest-flooding", "source_split": "tier3",
                "sample_stem": "b_part1", "image_t1": "b1.png", "image_t2": "b2.png",
                "change_caption": "Floodwater expanded across the road.",
            },
        ],
        data_root=tmp_path,
    )

    report = training_preflight(records, min_train_total=2, min_train_per_source=1, min_eval_per_source=1)

    assert report["source_counts"]["EBD"]["unassigned"] == 1
    assert report["source_counts"]["xBD"]["dev"] == 1
    assert report["ready"] is False
    assert "unassigned_split" in report["failures"]


def test_preflight_requires_both_ebd_and_xbd_sources(tmp_path: Path):
    records = build_manifest_records(
        [{
            "source_dataset": "EBD", "event_id": "PAKISTAN-FLOODING", "source_split": "raw",
            "sample_stem": "a", "image_t1": "a1.png", "image_t2": "a2.png",
            "change_caption": "Floodwater expanded across the road.",
        }],
        data_root=tmp_path,
    )

    report = training_preflight(records, min_train_total=1, min_train_per_source=1, min_eval_per_source=0)

    assert report["ready"] is False
    assert "missing_required_source:xBD" in report["failures"]


def test_preflight_uses_the_approved_lower_xbd_minimums(tmp_path: Path):
    records = []
    for source, counts in (("EBD", {"train": 300, "dev": 100, "test": 100}),
                           ("xBD", {"train": 150, "dev": 50, "test": 50})):
        for split, count in counts.items():
            records.extend(ManifestRecord(
                sample_id=f"{source}:{split}:{index}", source_dataset=source, source_split=split,
                event_id="PAKISTAN-FLOODING" if source == "EBD" else "midwest-flooding",
                scene_group_id=f"{source}:{split}:{index}", image_t1=f"{source}-{split}-{index}-pre.png",
                image_t2=f"{source}-{split}-{index}-post.png", caption="Floodwater expanded across the road.",
                caption_language="en", split=split,
            ) for index in range(count))

    report = training_preflight(records, min_train_total=1)

    assert report["ready"] is True
    assert report["minimums"]["xBD"] == {"train": 150, "eval": 50}


def test_freeze_splits_assigns_ebd_by_scene_and_preserves_xbd_official_split(tmp_path: Path):
    records = build_manifest_records(
        [
            {
                "source_dataset": "EBD", "event_id": "PAKISTAN-FLOODING", "source_split": "raw",
                "sample_stem": "ebd-scene-a", "image_t1": "a1.png", "image_t2": "a2.png",
                "change_caption": "Floodwater expanded over the road.",
            },
            {
                "source_dataset": "EBD", "event_id": "PAKISTAN-FLOODING", "source_split": "raw",
                "sample_stem": "ebd-scene-a_part2", "image_t1": "a3.png", "image_t2": "a4.png",
                "change_caption": "Floodwater expanded over the road.",
            },
            {
                "source_dataset": "xBD", "event_id": "midwest-flooding", "source_split": "tier3",
                "sample_stem": "xbd-scene", "image_t1": "x1.png", "image_t2": "x2.png",
                "change_caption": "Floodwater expanded over the road.",
            },
        ],
        data_root=tmp_path,
    )

    frozen = {record.sample_id: record.split for record in freeze_splits(records, seed=17)}

    assert frozen["ebd:PAKISTAN-FLOODING:ebd-scene-a"] in {"train", "dev", "test"}
    assert frozen["ebd:PAKISTAN-FLOODING:ebd-scene-a"] == frozen["ebd:PAKISTAN-FLOODING:ebd-scene-a_part2"]
    assert frozen["xbd:midwest-flooding:tier3:xbd-scene"] == "dev"


def test_freeze_splits_uses_versioned_xbd_scene_fallback_when_official_splits_are_absent(tmp_path: Path):
    records = build_manifest_records(
        [{
            "source_dataset": "xBD", "event_id": "midwest-flooding", "source_split": "train",
            "sample_stem": f"scene_{index:03d}_part1", "image_t1": f"{index}-pre.png", "image_t2": f"{index}-post.png",
            "change_caption": f"Floodwater expanded across road {index}.",
        } for index in range(100)],
        data_root=tmp_path,
    )

    splits = {record.split for record in freeze_splits(records, seed=17)}

    assert splits == {"train", "dev", "test"}


def test_freeze_splits_keeps_an_image_duplicate_cluster_together(tmp_path: Path):
    records = build_manifest_records(
        [
            {
                "source_dataset": "EBD", "event_id": "PAKISTAN-FLOODING", "source_split": "raw",
                "sample_stem": "scene_a", "image_t1": "a-pre.png", "image_t2": "a-post.png",
                "change_caption": "Water expanded along the road.",
            },
            {
                "source_dataset": "EBD", "event_id": "PAKISTAN-FLOODING", "source_split": "raw",
                "sample_stem": "scene_b", "image_t1": "b-pre.png", "image_t2": "b-post.png",
                "change_caption": "Water surrounded farmland.",
            },
        ],
        data_root=tmp_path,
    )

    frozen = freeze_splits(
        records,
        seed=17,
        duplicate_clusters={records[0].sample_id: "pair-duplicate", records[1].sample_id: "pair-duplicate"},
    )

    assert frozen[0].split == frozen[1].split


def test_rscc_audit_reads_only_change_caption_and_quarantines_missing_xbd_images(tmp_path: Path):
    ebd_images = tmp_path / "EBD" / "EBD" / "PAKISTAN-FLOODING" / "images"
    ebd_images.mkdir(parents=True)
    for suffix in ("pre", "post"):
        (ebd_images / f"PAKISTAN-FLOODING_000001_{suffix}_disaster.png").write_bytes(b"image")
    source = tmp_path / "RSCC_qvq.jsonl"
    rows = [
        {
            "pre_image": "/home/datasets/EBD/PAKISTAN-FLOODING/images/PAKISTAN-FLOODING_000001_pre_disaster.png",
            "post_image": "/home/datasets/EBD/PAKISTAN-FLOODING/images/PAKISTAN-FLOODING_000001_post_disaster.png",
            "change_caption": "Floodwater expanded across the road.",
        },
        {
            "pre_image": "/home/datasets/xbd/images-w512-h512/midwest-flooding/images/midwest-flooding_1_pre_disaster_part1.png",
            "post_image": "/home/datasets/xbd/images-w512-h512/midwest-flooding/images/midwest-flooding_1_post_disaster_part1.png",
            "change_caption": "Floodwater expanded across the road.",
        },
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    audited = audit_rscc_flood_jsonl(source, data_root=tmp_path, xbd_root=None)

    assert len(audited.accepted) == 1
    assert audited.accepted[0].source_dataset == "EBD"
    assert audited.quarantine[0]["reason"] == "image_path_unresolved"


def test_audit_does_not_mix_official_test_supplement_into_flat_rscc_xbd_corpus(tmp_path: Path):
    xbd_root = tmp_path / "external-xbd"
    images = xbd_root / "xView2" / "official-test-supplement" / "images-w512-h512" / "midwest-flooding"
    images.mkdir(parents=True)
    pre_name = "midwest-flooding_00000000_pre_disaster_part1.png"
    post_name = "midwest-flooding_00000000_post_disaster_part1.png"
    (images / pre_name).touch()
    (images / post_name).touch()
    source = tmp_path / "RSCC_qvq.jsonl"
    source.write_text(json.dumps({
        "pre_image": f"/home/datasets/xbd/images-w512-h512/midwest-flooding/images/{pre_name}",
        "post_image": f"/home/datasets/xbd/images-w512-h512/midwest-flooding/images/{post_name}",
        "change_caption": "Floodwater expanded across the road.",
    }) + "\n", encoding="utf-8")

    audited = audit_rscc_flood_jsonl(source, data_root=tmp_path, xbd_root=xbd_root)

    assert not audited.accepted
    assert audited.quarantine[0]["reason"] == "image_path_unresolved"


def test_audit_maps_derived_xbd_train_parts_with_a_split_specific_logical_path(tmp_path: Path):
    derived_root = tmp_path / "derived"
    images = derived_root / "train" / "images-w512-h512" / "midwest-flooding"
    images.mkdir(parents=True)
    pre_name = "midwest-flooding_00000001_pre_disaster_part1.png"
    post_name = "midwest-flooding_00000001_post_disaster_part1.png"
    (images / pre_name).touch()
    (images / post_name).touch()
    source = tmp_path / "RSCC_qvq.jsonl"
    source.write_text(json.dumps({
        "pre_image": f"/home/datasets/xbd/images-w512-h512/midwest-flooding/images/{pre_name}",
        "post_image": f"/home/datasets/xbd/images-w512-h512/midwest-flooding/images/{post_name}",
        "change_caption": "Floodwater expanded across the road.",
    }) + "\n", encoding="utf-8")

    audited = audit_rscc_flood_jsonl(
        source, data_root=tmp_path, xbd_root=None, derived_xbd_root=derived_root,
    )

    assert len(audited.accepted) == 1
    assert audited.accepted[0].source_split == "train"
    assert audited.accepted[0].image_t1.startswith("xBD/train/")


def test_derive_xbd_scene_parts_uses_the_verified_quadrant_order(tmp_path: Path):
    from PIL import Image

    pre = Image.new("RGB", (1024, 1024))
    post = Image.new("RGB", (1024, 1024))
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    boxes = [(0, 0), (512, 0), (0, 512), (512, 512)]
    for color, (x, y) in zip(colors, boxes, strict=True):
        pre.paste(color, (x, y, x + 512, y + 512))
        post.paste(tuple(reversed(color)), (x, y, x + 512, y + 512))
    pre_path = tmp_path / "midwest-flooding_00000001_pre_disaster.png"
    post_path = tmp_path / "midwest-flooding_00000001_post_disaster.png"
    pre.save(pre_path)
    post.save(post_path)

    pairs = derive_xbd_scene_parts(pre_path, post_path, output_dir=tmp_path / "derived")

    assert [pre_part.name for pre_part, _ in pairs] == [
        f"midwest-flooding_00000001_pre_disaster_part{index}.png" for index in range(1, 5)
    ]
    assert [Image.open(pre_part).getpixel((0, 0)) for pre_part, _ in pairs] == colors
    assert [Image.open(post_part).getpixel((0, 0)) for _, post_part in pairs] == [
        tuple(reversed(color)) for color in colors
    ]


def test_xbd_part_derivation_requires_an_exact_reference_match(tmp_path: Path):
    from PIL import Image

    raw_images = tmp_path / "raw"
    raw_images.mkdir()
    pre = raw_images / "midwest-flooding_00000001_pre_disaster.png"
    post = raw_images / "midwest-flooding_00000001_post_disaster.png"
    Image.new("RGB", (1024, 1024), "red").save(pre)
    Image.new("RGB", (1024, 1024), "blue").save(post)
    reference_parts = tmp_path / "reference"
    derive_xbd_scene_parts(pre, post, output_dir=reference_parts)

    assert validate_xbd_part_reference(raw_images, reference_parts) == 1
