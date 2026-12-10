"""Raw arrays and clip folders -> the collated batch the network reads."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import packing as IO
from . import batching as R


def view(
    rgb,
    depth=None,
    normal=None,
    iid=None,
    focal: float | None = None,
    c2w=None,
    times=None,
    static: bool = False,
    camera: bool | str = True,
) -> dict:
    return dict(
        rgb=rgb, depth=depth, normal=normal, iid=iid, focal=focal, c2w=c2w, times=times, static=static, camera=camera
    )


def make_batch(
    views: list,
    refs_folder: str | None = None,
    refs: list | None = None,
    short_side: int = 256,
    ref_groups: str = "frames_together",
) -> tuple:
    """The views of ONE sample (rendered together) + its references -> (collated batch, times).  The world frame is
    the first view's camera at frame 0.  ``c2w``: camera-to-world, OpenGL axes (+x right, +y up, looking along -z)."""
    IO.VIEW_BUCKETS = R.make_buckets(int(short_side), int(1024 * (short_side / 256) ** 2), 16)
    packed, wins, natives, names, statics = [], [], [], [], []
    canon = None
    times = None
    for i, v in enumerate(views):
        rgb = np.asarray(v["rgb"])
        T = len(rgb)
        c2w = None if v.get("c2w") is None else np.asarray(v["c2w"], np.float64)
        pos = c2w[:, :3, 3] if c2w is not None else np.zeros((T, 3))
        rot = c2w[:, :3, :3] if c2w is not None else np.repeat(np.eye(3)[None], T, 0)
        if canon is None:
            canon = (pos[0], rot[0])
        normal = v.get("normal")
        depth = v.get("depth")
        focal = float(v["focal"]) if v.get("focal") is not None else 0.5 * rgb.shape[2] / np.tan(np.radians(30))
        if normal is None and depth is not None:
            d = np.asarray(depth, np.float32)
            normal = np.stack(
                [
                    IO.normals_from_depth(
                        dt, focal, np.isfinite(dt) & (dt > 0), IO.SILHOUETTE_M * max(1.0, 192.0 / dt.shape[0])
                    )
                    for dt in d
                ]
            )
        tt = v.get("times")
        tt = np.arange(T) / 10.0 if tt is None else np.asarray(tt, np.float64)
        times = times if times is not None else [float(x) for x in tt]
        camera = (
            v.get("camera", True) if c2w is not None else (v.get("camera") if v.get("camera") == "pseudo" else False)
        )
        vw, win, hw = IO.pack_view(
            rgb,
            depth,
            normal,
            None if v.get("iid") is None else np.asarray(v["iid"], np.uint8),
            focal,
            pos,
            rot,
            canon,
            tt,
            camera=camera,
            static=bool(v.get("static")),
        )
        packed.append(vw)
        wins.append(win)
        natives.append(hw)
        names.append(v.get("name") or f"camera{i}")
        statics.append(bool(v.get("static")))
    if refs is None:
        if refs_folder is None:
            raise ValueError(
                "make_batch: give refs_folder (a folder with refs.json) or refs (prepared reference items)"
            )
        refs, _, records = IO.refs_from_json(Path(refs_folder), packed, wins, natives, names, statics, canon)
        kinds = [r["kind"] for r in records]
    else:
        kinds = [R.REF_KINDS[int(r["kind"])] for r in refs]
    groups, nxt = [], 1
    for k in kinds:
        if k == "frame" and ref_groups == "frames_together":
            groups.append(0)
        else:
            groups.append(nxt)
            nxt += 1
    refs = [{**ref, "group": torch.tensor(g, dtype=torch.int64)} for ref, g in zip(refs, groups)]
    sample = dict(views=packed, refs=refs, match_ids=R.match_ids(packed, refs), meta=dict(clip="api"))
    return R.collate([sample], "grouped"), times


def ref_groups(records: list, refs_json: list) -> list:
    """Overview photos -> group 0; every object's photos -> one group per object id; anything else its own group.
    ``refs_json[i]`` is the refs.json entry of ``records[i]`` (one record per entry, in order: the same file may be
    listed twice, e.g. as a camera's aligned frame and as an overview)."""
    groups, key_group = [], {}
    for rec, r in zip(records, refs_json):
        if r.get("kind") == "overview" and not r.get("K"):
            groups.append(0)
        else:
            key = int(r["iid"]) if r.get("iid") is not None else rec["name"]
            key_group.setdefault(key, 1 + len(key_group))
            groups.append(key_group[key])
    return groups


def _normals(depth: np.ndarray, focal: float) -> np.ndarray:
    """Camera-frame normals of every frame from its depth.  The frames are independent, so a few threads share them
    (NumPy releases the GIL in the large array operations); the result does not depend on the thread count."""

    def one(dt):
        return IO.normals_from_depth(
            dt, focal, np.isfinite(dt) & (dt > 0), IO.SILHOUETTE_M * max(1.0, 192.0 / dt.shape[0])
        )

    workers = min(8, os.cpu_count() or 1, len(depth))
    if workers <= 1:
        return np.stack([one(dt) for dt in depth])
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(one, depth)))


def collate(sample: dict) -> dict:
    return R.collate([sample], "grouped")


def build_batch(
    views: list,
    refs_folder: str,
    short_side: int = 256,
    max_refs: int = 8,
    aligned: bool = True,
    infill: bool = True,
    convention: str = "opengl",
) -> tuple:
    """The public input path: the views of ONE sample + a reference folder -> (collated batch, times, info).

    Differences from ``make_batch``: the references are grouped per object (overview photos together, every object's
    photos together), a whole-frame reference taken by a view's own STATIC camera (refs.json ``camera_of`` = the view's
    ``name``) is tagged as that view's aligned frame, and pixels without geometry and without an instance (depth
    invalid, id 255) are marked for in-fill from the references.  Each view is rendered at its own aspect ratio with the
    given short side (a multiple of 16).  ``convention``: axis convention of the refs.json ``c2w`` keys (the views'
    ``c2w`` are already in OpenGL axes)."""
    import json

    buckets = []
    for v in views:
        H, W = np.asarray(v["rgb"]).shape[1:3]
        long = int(round(short_side * max(W, H) / min(W, H) / 16)) * 16
        b = (short_side, long) if W >= H else (long, short_side)
        if b not in buckets:
            buckets.append(b)
    IO.VIEW_BUCKETS = buckets
    packed, wins, natives, names, statics = [], [], [], [], []
    canon = None
    times = None
    posed = any(v.get("c2w") is not None for v in views)  # reference photos with K / c2w need a world
    for i, v in enumerate(views):
        rgb = np.asarray(v["rgb"])
        T = len(rgb)
        c2w = None if v.get("c2w") is None else np.asarray(v["c2w"], np.float64)
        pos = c2w[:, :3, 3] if c2w is not None else np.zeros((T, 3))
        rot = c2w[:, :3, :3] if c2w is not None else np.repeat(np.eye(3)[None], T, 0)
        if canon is None:
            canon = (pos[0], rot[0])
        depth = None if v.get("depth") is None else np.asarray(v["depth"], np.float32)
        focal = float(v["focal"]) if v.get("focal") is not None else 0.5 * rgb.shape[2] / np.tan(np.radians(30))
        normal = v.get("normal")
        if normal is None and depth is not None:
            normal = _normals(depth, focal)
        tt = v.get("times")
        tt = np.arange(T) / 10.0 if tt is None else np.asarray(tt, np.float64)
        times = times if times is not None else [float(x) for x in tt]
        # no pose: a static camera still gets its intrinsics and its own camera group (so that a photo taken from it
        # can be aligned with it); a moving camera without poses has no camera at all
        camera = True if c2w is not None else ("pseudo" if v.get("static") else False)
        iid = None if v.get("iid") is None else np.asarray(v["iid"], np.uint8)
        if camera is True:
            vw, win, hw = IO.pack_view(
                rgb, depth, normal, iid, focal, pos, rot, canon, list(tt), static=bool(v.get("static"))
            )
        else:
            vw, win, hw = IO.pack_view(
                rgb, depth, normal, iid, focal, pos, rot, canon, list(tt), camera=camera, static=bool(v.get("static"))
            )
        packed.append(vw)
        wins.append(win)
        natives.append(hw)
        names.append(v.get("name") or f"camera{i}")
        statics.append(bool(v.get("static")))
    T = len(times)
    refs_json = json.loads((Path(refs_folder) / "refs.json").read_text())["refs"]
    movers = {n for n, st in zip(names, statics) if not st}
    stale = [
        r["file"] for r in refs_json if r.get("camera_of") and (r["camera_of"] not in names or r["camera_of"] in movers)
    ]
    if stale:
        # a photo taken by a camera that is not rendered in this call, or by a camera that moves: still a useful
        # picture of the scene, but it cannot be aligned with a view -> use it as an overview
        import os
        import tempfile

        refs_json = [
            dict({k: v for k, v in r.items() if k != "camera_of"}, kind="overview") if r["file"] in stale else r
            for r in refs_json
        ]
        with tempfile.TemporaryDirectory(prefix="robotdlss_refs_") as tmp:
            for f in Path(refs_folder).iterdir():
                if f.name != "refs.json" and f.is_file():
                    os.symlink(f.resolve(), Path(tmp) / f.name)
            (Path(tmp) / "refs.json").write_text(json.dumps({"refs": refs_json}))
            items, _, records = IO.refs_from_json(Path(tmp), packed, wins, natives, names, statics,
                                                  canon if posed else None, convention)
    else:
        items, _, records = IO.refs_from_json(Path(refs_folder), packed, wins, natives, names, statics,
                                              canon if posed else None, convention)
    keep = list(range(min(max_refs, len(items))))
    if len(records) != len(refs_json) or any(rec["name"] != r["file"] for rec, r in zip(records, refs_json)):
        raise RuntimeError("references: the records do not follow refs.json entry by entry")
    groups = ref_groups([records[i] for i in keep], [refs_json[i] for i in keep])
    tagged = []
    for i in keep:
        r = refs_json[i]  # (by position: a file listed twice keeps each entry's own camera_of)
        owner = names.index(r["camera_of"]) if aligned and r.get("camera_of") in names else -1
        if owner >= 0 and not statics[owner]:
            owner = -1
        vm = np.zeros((T, 2, 3), np.float32)
        if owner >= 0:
            vm[:, 0, 0] = vm[:, 1, 1] = 1.0
            tagged.append(records[i]["name"])
        items[i] = dict(
            items[i],
            same_view=torch.tensor(owner, dtype=torch.int64),
            view_map=torch.from_numpy(vm),
            view_map_valid=torch.tensor(owner >= 0),
        )
    items = [dict(items[i], group=torch.tensor(g, dtype=torch.int64)) for i, g in zip(keep, groups)]
    holes = []
    if infill:
        for k, vw in enumerate(packed):
            if views[k].get("depth") is None:  # no geometry at all: nothing tells modelled from unmodelled
                holes.append(0.0)
                continue
            ids = vw["src_iid"]
            hole = (~vw["src_depth_valid"][:, 0]) & (ids == R.IID_INVALID)
            packed[k] = dict(vw, src_iid=torch.where(hole, torch.full_like(ids, R.IID_INFILL), ids))
            holes.append(round(float(hole.float().mean()), 4))
    sample = dict(views=packed, refs=items, match_ids=R.match_ids(packed, items), meta=dict(clip="api"))
    info = dict(
        buckets=[list(b) for b in buckets],
        refs_used=[records[i]["name"] for i in keep],
        aligned=tagged,
        measured=[records[i]["name"] for i in keep if records[i]["camera"] == "measured"],
        refs_without_their_camera=stale,
        groups=groups,
        infill_share=holes,
    )
    return R.collate([sample], "grouped"), times, info
