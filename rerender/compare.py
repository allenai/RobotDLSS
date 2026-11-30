"""An HTML page that compares the recorded videos with the re-rendered ones.

Per episode:
  videos/<key>.mp4         every frame; one row per camera, columns = recorded | copy 0 | copy 1 | ...
                           (320 x 184 tiles by default, labels in the picture), H.264 +faststart
  videos/<key>__refs.jpg   the references each copy used, in refs.json order, with a caption under each
  index.html               one card per episode (prompt, frame count, render speed, the video, the references)

Open index.html in a browser from the output folder (the videos are relative links).
"""
from __future__ import annotations

import html
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

TILE = (320, 184)


def read_video(path: Path, tile=TILE) -> np.ndarray:
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, tile, interpolation=cv2.INTER_AREA))
    cap.release()
    if not out:
        raise FileNotFoundError(f"{path}: missing or unreadable video")
    return np.stack(out)                                               # BGR


def label(img, text):
    import cv2
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    sub = img[2:8 + h + 4, 2:10 + w]
    sub[:] = (sub * 0.35).astype(img.dtype)
    cv2.putText(img, text, (6, 6 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def short(cam: str) -> str:
    return cam if len(cam) <= 24 else cam[:11] + ".." + cam[-11:]


def compare_video(doc: dict, root: Path, copies: list, out: Path, tile=TILE, columns=None) -> dict:
    """``columns``: optional extra [(label, folder)] appended after the copies (e.g. another run)."""
    import av
    src = Path(doc["source"])
    cols = [("recorded", src)] + [(f"copy {k}", root / f"copy{k}" / doc["key"]) for k in copies] + list(columns or [])
    grid, T = [], None
    for cam in doc["cameras"]:
        row = []
        for name, d in cols:
            v = read_video(d / doc["videos"][cam], tile)
            T = len(v) if T is None else min(T, len(v))
            row.append((name, v))
        grid.append((cam, row))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.mp4")
    W, H = tile[0] * len(cols), tile[1] * len(doc["cameras"])
    from .dataset import video_rate
    rate = video_rate(src / doc["videos"][doc["cameras"][0]])
    with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as c:
        s = c.add_stream("libx264", rate=rate)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.options = {"crf": "25", "preset": "medium"}
        for t in range(T):
            rows = []
            for cam, row in grid:
                tiles = []
                for name, v in row:
                    f = v[t].copy()
                    label(f, f"{name} | {short(cam)}")
                    tiles.append(f)
                rows.append(np.concatenate(tiles, 1))
            frame = np.concatenate(rows, 0)[..., ::-1]
            for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    os.replace(tmp, out)
    return dict(frames=T, size=[W, H])


def refs_sheet(key: str, root: Path, copies: list, out: Path, h: int = 150) -> list:
    """One row per copy: its references in refs.json order, a caption under each."""
    import cv2
    rows, recs = [], []
    for k in copies:
        side = root / "_side" / f"copy{k}" / key
        doc = json.loads((side / "refs.json").read_text())
        tiles = []
        for r in doc["refs"]:
            img = cv2.imread(str(side / r["file"]))
            if img is None:
                continue
            w = max(1, int(img.shape[1] * h / img.shape[0]))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            cap = np.full((40, w, 3), 255, np.uint8)
            what = r.get("camera_of") or r.get("camera") or r.get("role") or ""
            name = r.get("name") or ""
            txt1 = f"{r['kind']} {what}"[:max(10, w // 6)]
            txt2 = (f"id {r['iid']} {name}" if r.get("iid") is not None else name or r.get("domain", ""))[:max(10, w // 6)]
            cv2.putText(cap, txt1, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(cap, txt2, (3, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(np.concatenate([img, cap], 0))
            tiles.append(np.full((h + 40, 6, 3), 255, np.uint8))
        head = np.full((h + 40, 110, 3), 255, np.uint8)
        cv2.putText(head, f"copy {k}", (8, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        rows.append(np.concatenate([head] + tiles, 1))
        recs.append(dict(copy=k, n_refs=len(doc["refs"])))
    width = max(r.shape[1] for r in rows)
    rows = [np.concatenate([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)], 1) for r in rows]
    sep = np.full((8, width, 3), 230, np.uint8)
    sheet = np.concatenate(sum(([r, sep] for r in rows), [])[:-1], 0)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return recs


def pick(root: Path, n: int, copies: list, seed: int = 0) -> list:
    """Up to ``n`` finished episodes, one per task where the key looks like <part>__<task>__<house>."""
    done = sorted(p.stem for p in (root / "_done").glob("*.json"))
    good = [k for k in done if all((root / "_side" / f"copy{c}" / k / "refs.json").exists() for c in copies)]
    by_group = defaultdict(list)
    for k in good:
        parts = k.split("__")
        by_group[parts[1] if len(parts) >= 3 else k].append(k)
    random.seed(seed)
    groups = list(by_group)
    random.shuffle(groups)
    return [random.choice(by_group[g]) for g in groups[:n]]


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#fafafa;--fg:#1d1d1f;--mut:#666;--card:#fff;--line:#e3e3e3}}
@media (prefers-color-scheme: dark){{:root{{--bg:#151515;--fg:#eee;--mut:#aaa;--card:#1f1f1f;--line:#333}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Segoe UI",sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:24px;margin:8px 0 4px}} p{{margin:8px 0}} .mut{{color:var(--mut)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:18px 0}}
.card h3{{margin:0 0 4px;font-size:16px;word-break:break-all}} video,img{{width:100%;height:auto;border-radius:6px;display:block}}
.refs{{margin-top:10px}} code{{font-size:13px}}
</style></head><body><main>
<h1>{title}</h1>
<p class="mut">{n} episodes from <code>{root}</code></p>
<p>Each video shows one camera per row and one version per column: the recorded simulator video on the left, then the
re-rendered copies. Below each video, the reference pictures every copy used, in the order of its refs.json, with their
kind (whole frame or close-up), the camera or object they show and the instance id.</p>
{cards}
</main></body></html>"""


def build(root: str, out: str, copies=(0,), n: int = 8, keys=None, title: str = "Recorded vs re-rendered",
          columns=None) -> str:
    root, out = Path(root), Path(out)
    copies = list(copies)
    keys = list(keys) if keys else pick(root, n, copies)
    cards = []
    for key in keys:
        doc = json.loads((root / "_done" / f"{key}.json").read_text())
        compare_video(doc, root, copies, out / "videos" / f"{key}.mp4", columns=[
            (name, Path(d) / key) for name, d in (columns or [])])
        refs_sheet(key, root, copies, out / "videos" / f"{key}__refs.jpg")
        ms = [str(c.get("ms_per_camera_frame")) for c in doc["copies"].values()]
        cards.append(f"""<div class="card"><h3>{html.escape(key)}</h3>
<p>"{html.escape(doc.get('prompt') or '')}" &middot; {doc['frames']} frames &middot; {len(doc['cameras'])} cameras &middot;
render {' / '.join(ms)} ms per camera-frame</p>
<video src="videos/{html.escape(key)}.mp4" controls muted loop playsinline preload="metadata"></video>
<img class="refs" src="videos/{html.escape(key)}__refs.jpg" alt="references of {html.escape(key)}" loading="lazy"></div>""")
    page = PAGE.format(title=html.escape(title), n=len(cards), root=html.escape(str(root)), cards="\n".join(cards))
    (out / "index.html").write_text(page)
    return str(out / "index.html")
