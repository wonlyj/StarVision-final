from pathlib import Path

from modules.flood_change_captioning.src.dedup import (
    assign_group_splits,
    cluster_image_pairs,
    cluster_records,
    image_sha256,
)


def test_exact_caption_duplicates_receive_stable_cluster_ids_independent_of_input_order():
    rows = [
        {"sample_id": "a", "scene_group_id": "event:a", "caption": "Floodwater expanded."},
        {"sample_id": "b", "scene_group_id": "event:b", "caption": "Floodwater expanded."},
    ]

    first = cluster_records(rows)
    second = cluster_records(list(reversed(rows)))

    assert first["a"] == first["b"]
    assert first == second


def test_duplicate_and_scene_groups_cannot_cross_splits():
    rows = [
        {"sample_id": "a1", "scene_group_id": "event:scene-a", "duplicate_cluster_id": "cluster-1"},
        {"sample_id": "a2", "scene_group_id": "event:scene-a", "duplicate_cluster_id": "cluster-2"},
        {"sample_id": "b", "scene_group_id": "event:scene-b", "duplicate_cluster_id": "cluster-1"},
    ]

    assignments = assign_group_splits(rows, seed=17)

    assert assignments["a1"] == assignments["a2"] == assignments["b"]


def test_image_sha256_is_content_addressed(tmp_path: Path):
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"same-content")
    second.write_bytes(b"same-content")

    assert image_sha256(first) == image_sha256(second)


def test_exact_image_pairs_form_a_stable_duplicate_cluster(tmp_path: Path):
    pre, post = tmp_path / "pre.bin", tmp_path / "post.bin"
    pre.write_bytes(b"before")
    post.write_bytes(b"after")
    rows = [
        {"sample_id": "b", "image_t1": pre, "image_t2": post},
        {"sample_id": "a", "image_t1": pre, "image_t2": post},
    ]

    clusters = cluster_image_pairs(rows)

    assert clusters["a"] == clusters["b"]
    assert clusters["a"].startswith("pair-")


def test_near_identical_image_pairs_share_a_cluster(tmp_path: Path):
    from PIL import Image

    first_pre, first_post = tmp_path / "first-pre.png", tmp_path / "first-post.png"
    second_pre, second_post = tmp_path / "second-pre.png", tmp_path / "second-post.png"
    Image.new("L", (32, 32), 40).save(first_pre)
    Image.new("L", (32, 32), 80).save(first_post)
    near_pre, near_post = Image.open(first_pre).copy(), Image.open(first_post).copy()
    near_pre.putpixel((0, 0), 41)
    near_post.putpixel((0, 0), 81)
    near_pre.save(second_pre)
    near_post.save(second_post)

    clusters = cluster_image_pairs([
        {"sample_id": "first", "image_t1": first_pre, "image_t2": first_post},
        {"sample_id": "second", "image_t1": second_pre, "image_t2": second_post},
    ])

    assert clusters["first"] == clusters["second"]


def test_visually_different_uniform_pairs_do_not_collide_in_average_hash(tmp_path: Path):
    from PIL import Image

    paths = [tmp_path / f"image-{index}.png" for index in range(4)]
    for path, value in zip(paths, (20, 30, 200, 220), strict=True):
        Image.new("L", (32, 32), value).save(path)

    clusters = cluster_image_pairs([
        {"sample_id": "dark", "image_t1": paths[0], "image_t2": paths[1]},
        {"sample_id": "light", "image_t1": paths[2], "image_t2": paths[3]},
    ])

    assert clusters["dark"] != clusters["light"]
