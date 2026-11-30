"""CPU-only checks (no weights needed):  pytest tests/test_cpu.py"""
import json

import numpy as np
import pytest

import robotdlss
from robotdlss import View, load_clip, save_clip
from robotdlss.cli import _check


def _clip(tmp_path, convention="opencv"):
    rng = np.random.RandomState(0)
    T, H, W = 3, 96, 160
    ids = np.zeros((T, H, W), np.uint8)
    ids[:, 30:60, 40:80] = 10
    ids[:, 10:30, 100:140] = 1
    depth = np.full((T, H, W), 1.5, np.float32)
    views = [View(rgb=rng.randint(0, 255, (T, H, W, 3), np.uint8), depth=depth, ids=ids, focal=140.0,
                  cam_to_world=np.eye(4), static=True, name="front")]
    d = tmp_path / "clip"
    save_clip(str(d), views, fps=10, convention=convention)
    import cv2

    (d / "refs").mkdir()
    cv2.imwrite(str(d / "refs" / "scene.png"), rng.randint(0, 255, (120, 200, 3), np.uint8))
    cv2.imwrite(str(d / "refs" / "scene_ids.png"), np.zeros((120, 200), np.uint8))
    cv2.imwrite(str(d / "refs" / "obj.png"), rng.randint(0, 255, (64, 64, 3), np.uint8))
    m = np.zeros((64, 64), np.uint8)
    m[16:48, 16:48] = 255
    cv2.imwrite(str(d / "refs" / "obj_mask.png"), m)
    refs = [dict(file="scene.png", kind="overview", iid_map="scene_ids.png"),
            dict(file="obj.png", kind="crop", mask="obj_mask.png", iid=10)]
    (d / "refs" / "refs.json").write_text(json.dumps({"refs": refs}))
    return d


def test_version():
    assert robotdlss.__version__


def test_clip_roundtrip(tmp_path):
    d = _clip(tmp_path)
    c = load_clip(str(d))
    assert len(c.views) == 1 and c.views[0].rgb.shape == (3, 96, 160, 3)
    assert c.views[0].ids.dtype == np.uint8 and c.views[0].depth.shape == (3, 96, 160)
    assert c.convention == "opencv" and c.fps == 10


def test_check_ok(tmp_path):
    assert _check(str(_clip(tmp_path)), sheet=True) == 0


def test_check_finds_reserved_ids(tmp_path):
    d = _clip(tmp_path)
    z = np.load(d / "cameras" / "front" / "ids.npz")["ids"].copy()
    z[:, :5, :5] = 5
    np.savez_compressed(d / "cameras" / "front" / "ids.npz", ids=z)
    assert _check(str(d), sheet=False) >= 1


def test_batch_builds(tmp_path):
    pytest.importorskip("torch")
    from robotdlss._core import inputs

    c = load_clip(str(_clip(tmp_path)))
    v = c.views[0]
    packed = inputs.view(v.rgb, depth=v.depth, iid=v.ids, focal=v.focal, c2w=np.repeat(np.eye(4)[None], 3, 0),
                         times=c.times, static=True)
    packed["name"] = "front"
    batch, times, info = inputs.build_batch([packed], c.references, short_side=96)
    assert len(times) == 3 and info["refs_used"] == ["scene.png", "obj.png"]
    g = next(iter(batch["views"].values()))
    assert g["src_rgb"].shape[1] == 3


def test_same_file_twice_keeps_aligned_frame(tmp_path):
    """A photo listed twice in refs.json (as a static camera's aligned frame and as an overview) keeps both roles."""
    pytest.importorskip("torch")
    from robotdlss._core import inputs

    d = _clip(tmp_path)
    refs = json.loads((d / "refs" / "refs.json").read_text())["refs"]
    refs = [dict(file="scene.png", kind="frame", camera_of="front")] + refs
    (d / "refs" / "refs.json").write_text(json.dumps({"refs": refs}))
    c = load_clip(str(d))
    v = c.views[0]
    packed = inputs.view(v.rgb, depth=v.depth, iid=v.ids, focal=v.focal, c2w=np.repeat(np.eye(4)[None], 3, 0),
                         times=c.times, static=True)
    packed["name"] = "front"
    batch, times, info = inputs.build_batch([packed], c.references, short_side=96)
    assert info["aligned"] == ["scene.png"] and len(info["refs_used"]) == 3


def test_moving_camera_photo_is_not_aligned(tmp_path):
    """A photo with camera_of = a MOVING view is used as an overview, never as that view's aligned frame."""
    pytest.importorskip("torch")
    from robotdlss._core import inputs

    d = _clip(tmp_path)
    refs = json.loads((d / "refs" / "refs.json").read_text())["refs"]
    refs = [dict(file="scene.png", kind="frame", camera_of="front")] + refs
    (d / "refs" / "refs.json").write_text(json.dumps({"refs": refs}))
    c = load_clip(str(d))
    v = c.views[0]
    packed = inputs.view(v.rgb, depth=v.depth, iid=v.ids, focal=v.focal, c2w=np.repeat(np.eye(4)[None], 3, 0),
                         times=c.times, static=False)
    packed["name"] = "front"
    batch, times, info = inputs.build_batch([packed], c.references, short_side=96)
    assert info["aligned"] == []
