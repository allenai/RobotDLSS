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


def _rot(ax, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][ax]
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def _measured_clip(tmp_path, convention, ref_pose=None, with_pose=True, keys=("K", "c2w")):
    """One static camera with a rotated pose (given in `convention`) and one photo of the camera's size with K / c2w."""
    T, H, W = 3, 96, 160
    pose_cv = np.eye(4)  # the camera in OpenCV axes, then expressed in the requested convention
    pose_cv[:3, :3] = _rot(1, 30) @ _rot(0, -20)
    pose_cv[:3, 3] = [0.3, -0.2, 1.0]
    to = np.diag([1.0, -1.0, -1.0, 1.0]) if convention == "opengl" else np.eye(4)
    pose = pose_cv @ to
    views = [View(rgb=np.zeros((T, H, W, 3), np.uint8), depth=np.full((T, H, W), 1.5, np.float32),
                  ids=np.zeros((T, H, W), np.uint8), focal=140.0, cam_to_world=pose if with_pose else None,
                  static=True, name="front")]
    d = tmp_path / f"clip_{convention}"
    save_clip(str(d), views, fps=10, convention=convention)
    import cv2

    (d / "refs").mkdir()
    cv2.imwrite(str(d / "refs" / "photo.png"), np.zeros((H, W, 3), np.uint8))
    K = [[140.0, 0.0, (W - 1) / 2], [0.0, 140.0, (H - 1) / 2], [0.0, 0.0, 1.0]]
    ref = dict(file="photo.png", kind="overview", K=K, c2w=(pose if ref_pose is None else ref_pose @ to).tolist())
    ref = {k: x for k, x in ref.items() if k not in ("K", "c2w") or k in keys}
    (d / "refs" / "refs.json").write_text(json.dumps({"refs": [ref]}))
    return d, pose_cv


def _measured_batch(d):
    from robotdlss._core import inputs
    from robotdlss.api import _to_opengl

    c = load_clip(str(d))
    v = c.views[0]
    c2w = None if v.cam_to_world is None else _to_opengl(v.cam_to_world, len(v.rgb), c.convention)
    packed = inputs.view(v.rgb, depth=v.depth, iid=v.ids, focal=v.focal, c2w=c2w, times=c.times, static=True,
                         camera=c2w is not None)
    packed["name"] = "front"
    batch, _, info = inputs.build_batch([packed], c.references, short_side=96, convention=c.convention)
    ref = next(iter(batch["refs"].values()))
    view = next(iter(batch["views"].values()))
    return ref, view, info


@pytest.mark.parametrize("convention", ["opencv", "opengl"])
def test_measured_reference_is_its_camera(tmp_path, convention):
    """A photo with K / c2w of the clip camera itself gets that camera's pose, in either axis convention."""
    pytest.importorskip("torch")
    d, _ = _measured_clip(tmp_path, convention)
    ref, view, info = _measured_batch(d)
    assert info["measured"] == ["photo.png"]
    assert bool(ref["camera_valid"][0])
    np.testing.assert_allclose(ref["cam_c2w"][0].numpy(), view["cam_c2w"][0, 0].numpy(), atol=1e-5)


def test_measured_reference_same_in_both_conventions(tmp_path):
    """The same physical camera, written in OpenCV or in OpenGL axes, gives the same reference camera."""
    pytest.importorskip("torch")
    shifted = np.eye(4)
    shifted[:3, :3] = _rot(1, 30) @ _rot(0, -20)
    shifted[:3, 3] = shifted[:3, :3] @ np.array([0.1, 0.0, 0.0]) + [0.3, -0.2, 1.0]  # 0.1 m along the camera's x
    out = {}
    for conv in ("opencv", "opengl"):
        d, _ = _measured_clip(tmp_path, conv, ref_pose=shifted)
        ref, _, _ = _measured_batch(d)
        out[conv] = (ref["cam_K"][0].numpy(), ref["cam_c2w"][0].numpy())
    np.testing.assert_allclose(out["opencv"][0], out["opengl"][0], atol=1e-4)
    np.testing.assert_allclose(out["opencv"][1], out["opengl"][1], atol=1e-5)
    np.testing.assert_allclose(out["opencv"][1][:3, 3], [0.1, 0.0, 0.0], atol=1e-5)  # relative to the clip camera


def test_measured_reference_needs_a_posed_camera(tmp_path):
    pytest.importorskip("torch")
    d, _ = _measured_clip(tmp_path, "opencv", with_pose=False)
    with pytest.raises(ValueError, match="no camera of this clip has a pose"):
        _measured_batch(d)


def test_measured_reference_needs_both_keys(tmp_path):
    pytest.importorskip("torch")
    d, _ = _measured_clip(tmp_path, "opencv", keys=("K",))
    with pytest.raises(ValueError, match="give both 'K' and 'c2w'"):
        _measured_batch(d)


def test_check_measured_reference(tmp_path, capsys):
    d, _ = _measured_clip(tmp_path, "opencv")
    assert _check(str(d), sheet=False) == 0
    assert "measured camera" in capsys.readouterr().out
    # the photo's camera turned around (looking away from the scene): the convention note
    away = np.eye(4)
    away[:3, :3] = _rot(1, 30) @ _rot(0, -20) @ _rot(1, 180)
    away[:3, 3] = [0.3, -0.2, 1.0]
    d, _ = _measured_clip(tmp_path / "b", "opencv", ref_pose=away)
    assert _check(str(d), sheet=False) == 0
    assert "wrong axis convention" in capsys.readouterr().out
    # a mirrored matrix is not a pose
    refs = json.loads((d / "refs" / "refs.json").read_text())
    refs["refs"][0]["c2w"] = np.diag([1.0, 1.0, -1.0, 1.0]).tolist()
    (d / "refs" / "refs.json").write_text(json.dumps(refs))
    assert _check(str(d), sheet=False) == 1
    assert "must be a rotation" in capsys.readouterr().out
