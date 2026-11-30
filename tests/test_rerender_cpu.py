"""CPU tests of the dataset re-render workflow (no dataset, no GPU, no model)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rerender import config, refgen, step0, styles, worker  # noqa: E402


def test_preset_id_rules():
    p = config.load_preset("molmospaces")
    assert p.id_of("robot_0/link3") == (1, "robot")
    assert p.id_of("target_object/abc") == (10, "pickup")
    assert p.id_of("support_object/xyz") == (11, "receptacle")
    assert p.id_of("support_object_3/xyz") == (14, "object")
    assert p.id_of("workspace_table/t/variant") == (40, "support")
    assert p.id_of("house/wall_1") == (0, "background")
    assert p.id_of("") == (0, "background")


def test_preset_from_file(tmp_path):
    f = tmp_path / "mine.json"
    f.write_text(json.dumps(dict(name="mine", cameras=["front"], ids=[
        dict(match="^arm/", id=1, role="robot"), dict(match="^thing_(\\d+)/", id=20, add_group=1, role="object")])))
    p = config.load_preset(str(f))
    assert p.id_of("thing_7/geom") == (27, "object")
    with pytest.raises(ValueError):
        config.IdRule(match="x", id=3, role="nonsense")
    f.write_text(json.dumps(dict(name="bad", camera=["typo"])))
    with pytest.raises(ValueError):
        config.load_preset(str(f))


def test_prompt_nouns():
    assert step0.prompt_nouns("drop the bottle cork into the coffee mug") == ("bottle cork", "coffee mug")
    assert step0.prompt_nouns("put the apple on the book.") == ("apple", "book")
    assert step0.prompt_nouns("pick something up") == ("object", "container")


def test_styles_seeded_and_guarded():
    a = styles.sample("ep_1", 0, "red mug", "bowl", guard_texts=["put the red mug in the bowl"],
                      scene_views=["a", "b", "c", "d"], n_robot_photos=3)
    b = styles.sample("ep_1", 0, "red mug", "bowl", guard_texts=["put the red mug in the bowl"],
                      scene_views=["a", "b", "c", "d"], n_robot_photos=3)
    c = styles.sample("ep_1", 1, "red mug", "bowl", guard_texts=["put the red mug in the bowl"],
                      scene_views=["a", "b", "c", "d"], n_robot_photos=3)
    assert a == b and a != c
    assert len(a["compose"]["scene_views"]) == 3 and 0 <= a["robot"][0] < 3
    for v in (a, c):                                    # the prompt names a colour: no object colour change
        for o in v["objects"].values():
            assert o.get("colour") is None
    p = styles.scene_prompt(a, "The robot is a test arm.")
    assert "red mug" in p and "The robot is a test arm." in p
    salted = styles.sample("ep_1", 0, "red mug", "bowl", scene_views=["a", "b", "c", "d"], salt="x")
    assert salted["seed"] != a["seed"]


def test_edge_recall():
    from rerender.replay import edge_recall
    img = np.zeros((96, 128, 3), np.uint8)
    img[30:60, 40:90] = 200
    assert edge_recall(img, img) > 0.99
    moved = np.roll(img, 30, axis=1)
    assert edge_recall(img, moved) < 0.8


def test_consistency():
    img = np.full((64, 64, 3), (200, 30, 30), np.uint8)
    m = np.zeros((64, 64), bool)
    m[16:48, 16:48] = True
    other = np.full((64, 64, 3), (30, 30, 200), np.uint8)
    assert styles.consistency(img, m, [img], [m])["passed"]
    assert not styles.consistency(img, m, [other], [m])["passed"]
    assert styles.consistency(img, m, [], [])["unchecked"]


def test_robot_photos(tmp_path):
    import cv2
    img = np.full((300, 200, 3), 90, np.uint8)
    mask = np.zeros((300, 200), np.uint8)
    mask[50:250, 60:140] = 255
    cv2.imwrite(str(tmp_path / "arm.jpg"), img)
    cv2.imwrite(str(tmp_path / "arm_mask.png"), mask)
    (tmp_path / "refs.json").write_text(json.dumps(dict(refs=[dict(file="arm.jpg", kind="crop", mask="arm_mask.png",
                                                                   iid=1)])))
    photos = refgen.load_robot_photos(str(tmp_path))
    assert len(photos) == 1 and photos[0]["mask"].sum() == 200 * 80
    crop, m = refgen.robot_crop(photos[0])
    assert crop.shape == (256, 256, 3) and m.shape == (256, 256) and m.any()


def test_shipped_robot_photos(tmp_path):
    p = config.load_preset("molmospaces")
    folder = p.robot_photos_dir()
    assert folder.endswith("robot_photos/franka_robotiq")
    photos = refgen.load_robot_photos(folder)
    assert len(photos) == 2
    for ph in photos:
        assert 0.03 < ph["mask"].mean() < 0.3                      # the arm, not the whole picture
        crop, m = refgen.robot_crop(ph)
        assert crop.shape == (256, 256, 3) and m.mean() > 0.1
    # a preset of your own: relative to the preset file first; a missing folder is an error, not a silent fallback
    (tmp_path / "arm").mkdir()
    (tmp_path / "arm" / "refs.json").write_text(json.dumps(dict(refs=[])))
    f = tmp_path / "mine.json"
    f.write_text(json.dumps(dict(name="mine", robot_photos="arm")))
    assert config.load_preset(str(f)).robot_photos_dir() == str(tmp_path / "arm")
    f.write_text(json.dumps(dict(name="mine", robot_photos="missing")))
    with pytest.raises(FileNotFoundError):
        config.load_preset(str(f)).robot_photos_dir()
    f.write_text(json.dumps(dict(name="mine")))
    assert config.load_preset(str(f)).robot_photos_dir() == ""


def test_claims(tmp_path):
    a = worker.Claims(tmp_path, worker=0, stale_h=1.0)
    b = worker.Claims(tmp_path, worker=1, stale_h=1.0)
    assert a.take("ep") and not b.take("ep")
    a.release("ep")
    assert b.take("ep")
    worker.Claims(tmp_path, worker=1, stale_h=1.0)       # a restarted worker 1 frees its own claims
    assert a.take("ep")
    f = tmp_path / "_claims" / "old.claim"
    f.write_text(json.dumps(dict(worker=5)))
    os.utime(f, (0, 0))                                   # older than the stale limit: taken over
    assert b.take("old")


class _TintPipe:
    """Fake editor: the anchor edit is the identity; every edit with a second image (the other scene frames) turns
    the picture red, so the table-colour check drops those frames."""
    device = "cpu"

    def __call__(self, image, prompt, height, width, num_inference_steps, guidance_scale, generator):
        from PIL import Image
        x = np.asarray(image[0]).copy()
        if len(image) > 1:
            x[..., 0] = 230
            x[..., 1:] = 20

        class R:
            images = [Image.fromarray(x)]
        return R()


def test_refgen_repeated_anchor_gets_own_file(tmp_path):
    H, W = 96, 128
    ids = np.zeros((H, W), np.uint8)
    ids[50:, :] = 40                                    # the table
    ids[20:40, 30:60] = 10                              # the object to move
    ids[60:80, 80:100] = 1                              # the robot
    rgb = np.full((H, W, 3), 150, np.uint8)
    rgb[50:] = (120, 90, 60)
    rgb[20:40, 30:60] = (200, 200, 40)
    rgb[45:50, :] = 30                                  # edges for the layout check
    views = {c: dict(rgb=rgb.copy(), ids=ids.copy(), kind="frame", camera=c) for c in ("a", "b", "c")}
    views["closeup_pickup_10"] = dict(rgb=rgb.copy(), ids=ids.copy(), kind="crop", role="pickup", iid=10, name="cup")
    v = styles.sample("ep", 0, "cup", "bowl", scene_views=["a", "b", "c"])
    v["compose"]["scene_views"] = ["a", "b", "c"]
    inst = [dict(id=10, role="pickup", root="obj/cup", uid="cup", category="cup"),
            dict(id=40, role="support", root="table/t", uid="t", category="table")]
    doc = refgen.build(_TintPipe(), views, v, str(tmp_path), inst, static_cameras=["a", "b", "c"])
    frames = [r for r in doc["refs"] if r["kind"] == "frame"]
    assert len(frames) == 3 and len({r["file"] for r in frames}) == 3          # one entry per file
    assert frames[0].get("camera_of") == "a"
    assert sorted(doc["record"]["table_check"]["dropped"]) == ["b", "c"]
    assert all(r.get("repeat_of") == "frame_a.png" and "camera_of" not in r for r in frames[1:])
    assert all((tmp_path / r["file"]).exists() for r in doc["refs"])
    assert len(doc["refs"]) == 7 and sum(r["kind"] == "crop" for r in doc["refs"]) == 4
