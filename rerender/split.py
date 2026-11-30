"""New splits over the re-rendered episodes, in the layout of the source split.

For every copy k: ``<out-base>/<name>-c<k>/``; for all copies together: ``<out-base>/<name>-all/`` (link names get
``__c<k>``):

    train/, val/                              one link per episode -> <root>/copy<k>/<key>/ (the re-rendered videos
                                              with the recorded names, the linked h5 and records)
    {train,val}/valid_trajectory_index.json   the source entries of the finished episodes (renamed in "-all")
    stats.json                                copied (actions and states are unchanged)
    split-manifest.json                       the source manifest + a "rerender" block (copies, cameras, counts,
                                              missing episodes)

Only episodes with a done record and every rendered video are linked; the rest are listed as missing.
``check_frames`` decodes the videos of that many random episodes and compares frame counts with the h5.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path


def frames_of(path: Path) -> int:
    import av
    try:
        with av.open(str(path)) as c:
            return sum(1 for _ in c.decode(video=0))
    except Exception:
        return -1


def build(root: str, split_dir: str, out_base: str, name: str | None = None, copies=(0,), check_frames: int = 20,
          path_map=()) -> dict:
    from . import dataset
    root, base = Path(root), Path(out_base)
    split = dataset.Split(split_dir, path_map)
    name = name or f"{split.path.name}-rerender"
    manifest = split.manifest()
    stats = (split.path / "stats.json").read_text() if (split.path / "stats.json").exists() else None
    index = {s: split.index(s) for s in dataset.SUBSETS}
    ok = {k: [] for k in copies}
    missing = {k: [] for k in copies}
    for e in split.episodes():
        done = root / "_done" / f"{e.key}.json"
        doc = json.loads(done.read_text()) if done.exists() else None
        for k in copies:
            d = root / f"copy{k}" / e.key
            good = doc is not None and str(k) in {str(c) for c in doc.get("copies", {})} and (d / e.h5).exists() \
                and all((d / v).exists() for v in doc.get("videos", {}).values())
            (ok if good else missing)[k].append((e, d))
    groups = {f"c{k}": [(e, d, e.key) for e, d in ok[k]] for k in copies}
    if len(copies) > 1:
        groups["all"] = [(e, d, f"{e.key}__c{k}") for k in copies for e, d in ok[k]]
    report = {}
    for g, items in groups.items():
        out = base / f"{name}-{g}"
        for s in dataset.SUBSETS:
            (out / s).mkdir(parents=True, exist_ok=True)
        idx = {s: {} for s in dataset.SUBSETS}
        for e, d, link in items:
            lk = out / e.subset / link
            if lk.is_symlink() or lk.exists():
                lk.unlink()
            os.symlink(os.path.abspath(d), lk)
            src_entry = index[e.subset][e.key]
            idx[e.subset][link] = {f"{link}/{Path(f).name}": v for f, v in src_entry.items()}
        for s in dataset.SUBSETS:
            (out / s / "valid_trajectory_index.json").write_text(json.dumps(idx[s], indent=1))
        if stats is not None:
            (out / "stats.json").write_text(stats)
        m = dict(manifest)
        m["rerender"] = dict(renderer="RobotDLSS (all cameras of an episode together, long-term memory)",
                             references="FLUX.2 [klein] 4B edits of the step-0 views, one seeded look per copy",
                             root=str(root.resolve()), copies=list(copies) if g == "all" else [int(g[1:])],
                             episodes={s: len(idx[s]) for s in dataset.SUBSETS},
                             missing={f"c{k}": [e.key for e, _ in missing[k]] for k in copies})
        (out / "split-manifest.json").write_text(json.dumps(m, indent=1))
        report[g] = dict(dir=str(out), **{s: len(idx[s]) for s in dataset.SUBSETS})
    bad = []
    first = ok[copies[0]]
    if check_frames and first:
        random.seed(0)
        import h5py
        for e, d in random.sample(first, min(check_frames, len(first))):
            with h5py.File(d / e.h5, "r") as h:
                T = int(h[f"{e.traj}/obs/agent/qpos"].shape[0])
            doc = json.loads((root / "_done" / f"{e.key}.json").read_text())
            for c, v in doc["videos"].items():
                n = frames_of(d / v)
                if n != T:
                    bad.append((e.key, c, n, T))
    report["missing"] = {f"c{k}": len(missing[k]) for k in copies}
    report["frame_check"] = dict(checked=min(check_frames, len(first)), bad=bad[:20], n_bad=len(bad))
    (base / f"{name}.report.json").write_text(json.dumps(report, indent=1))
    return report
