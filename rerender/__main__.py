"""Command line of the dataset re-render workflow: ``python -m rerender <command> ...`` from the repository root.

    list     the episodes of a split
    check    replay one episode and check it against the recorded video (no model, no GPU needed)
    run      re-render a split: one worker per GPU on this machine (resumable; references and videos)
    worker   one worker process (``run`` starts these; use it directly on a cluster)
    status   progress of an output folder
    split    build the new splits over the finished episodes
    compare  an HTML page: recorded vs re-rendered videos, side by side
"""
from __future__ import annotations

import argparse
import json
import sys


def _dataset_args(ap):
    ap.add_argument("--split", required=True, help="split folder (split-manifest.json, train/, val/)")
    ap.add_argument("--preset", default="molmospaces", help="dataset preset: a name in rerender/presets or a .json path")
    ap.add_argument("--path-map", default="", help="rewrite link targets mounted elsewhere: /old/prefix=/new/prefix,...")
    ap.add_argument("--categories", default="", help="optional JSON {asset uid: category} to name objects in prompts")
    ap.add_argument("--pose-convention", default="auto", choices=("auto", "opencv", "opengl"),
                    help="axes of the h5 cam2world_gl field; auto = compare with extrinsic_cv")


def _worker_args(ap):
    _dataset_args(ap)
    ap.add_argument("--out", required=True, help="output folder (shared by all workers)")
    ap.add_argument("--copies", default="0", help="appearance copies to make, e.g. 0,1")
    ap.add_argument("--episodes", default="", help="only these episode keys (comma-separated)")
    ap.add_argument("--subsets", default="train,val")
    ap.add_argument("--max-episodes", type=int, default=0, help="stop each worker after this many episodes (0 = all)")
    ap.add_argument("--robot-refs", default="", help="folder of real robot photos (refs.json format, robot = id 1); "
                    "default: the preset's robot_photos (molmospaces: photos of a real Franka arm with a Robotiq "
                    "gripper, rerender/robot_photos/franka_robotiq); 'none': a cut of the robot from an edited frame")
    ap.add_argument("--refs-from", default="", help="use existing reference folders <dir>/copy<k>/<key>/ instead of "
                    "generating them (e.g. <earlier out>/_side)")
    ap.add_argument("--refs-only", action="store_true", help="only write the reference folders (no rendering)")
    ap.add_argument("--seed-salt", default="", help="changes every seeded appearance draw (default: none)")
    ap.add_argument("--edit-steps", type=int, default=4, help="FLUX.2 [klein] steps per edit")
    ap.add_argument("--model", default="", help="RobotDLSS weights: Hub id or local folder (default: the package's)")
    ap.add_argument("--flux", default="", help="FLUX.2 [klein] 4B for the renderer (transformer + VAE)")
    ap.add_argument("--editor", default="black-forest-labs/FLUX.2-klein-4B",
                    help="FLUX.2 [klein] 4B for the reference edits (full pipeline incl. text encoder)")
    ap.add_argument("--speed", default="fast", choices=("fast", "balanced", "exact", "reference"))
    ap.add_argument("--renderer", default="robotdlss", help="'robotdlss' or module:Class with the same interface")
    ap.add_argument("--files", default="link", choices=("link", "copy"),
                    help="how the non-video files of an episode reach the output: hard link (default) or copy")
    ap.add_argument("--link-extras", action="store_true", help="also link extras/ (states, model) into the output")
    ap.add_argument("--crf", type=int, default=23, help="H.264 quality of the written videos")
    ap.add_argument("--keep-debug-frac", type=float, default=0.03,
                    help="share of episodes whose step-0 views and raw edits are kept next to the references")
    ap.add_argument("--stale-h", type=float, default=3.0, help="a claim older than this is taken over")
    ap.add_argument("--tries", type=int, default=2, help="attempts per episode before it stays failed")
    ap.add_argument("--recycle-after-frames", type=int, default=0,
                    help="restart the worker process after an episode of at least this many (padded) frames")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rerender", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="the episodes of a split")
    _dataset_args(p)
    p.add_argument("--limit", type=int, default=20)

    p = sub.add_parser("check", help="replay one episode and compare with the recorded video")
    _dataset_args(p)
    p.add_argument("--episode", default="", help="episode key (default: the first of the split)")
    p.add_argument("--out", default="", help="folder for check.jpg (default: no picture)")

    p = sub.add_parser("run", help="re-render: one worker per GPU on this machine")
    _worker_args(p)
    p.add_argument("--gpus", default="all", help="GPU indices, e.g. 0,1,2,3 (default: all)")
    p.add_argument("--worker-offset", type=int, default=0, help="index of this machine's first worker (clusters)")
    p.add_argument("--n-workers", type=int, default=0, help="total workers over all machines (default: this one's)")
    p.add_argument("--max-restarts", type=int, default=3, help="restarts of a crashed worker")

    p = sub.add_parser("worker", help="one worker process")
    _worker_args(p)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=1)

    p = sub.add_parser("status", help="progress of an output folder")
    p.add_argument("--out", required=True)

    p = sub.add_parser("split", help="new splits over the finished episodes")
    p.add_argument("--out", required=True, help="the re-render output folder")
    p.add_argument("--split", required=True, help="the source split")
    p.add_argument("--out-base", required=True, help="folder that receives the new split folders")
    p.add_argument("--name", default="", help="name of the new splits (default: <source>-rerender)")
    p.add_argument("--copies", default="0")
    p.add_argument("--check-frames", type=int, default=20)
    p.add_argument("--path-map", default="")

    p = sub.add_parser("compare", help="HTML page: recorded vs re-rendered")
    p.add_argument("--out", required=True, help="the re-render output folder")
    p.add_argument("--page", required=True, help="folder for index.html and the videos")
    p.add_argument("--copies", default="0")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--episodes", default="")
    p.add_argument("--title", default="Recorded vs re-rendered")

    a = ap.parse_args(argv)
    if a.cmd == "list":
        from . import dataset
        eps = dataset.Split(a.split, dataset.parse_path_map(a.path_map)).episodes()
        n = sum(e.n_valid or 0 for e in eps)
        for e in eps[: a.limit]:
            print(f"{e.subset}\t{e.key}\t{e.n_valid}\t{e.dir}")
        print(f"{len(eps)} episodes ({sum(e.subset == 'train' for e in eps)} train, "
              f"{sum(e.subset == 'val' for e in eps)} val), {n} frames")
        return 0
    if a.cmd == "check":
        from .check import check_episode
        rep = check_episode(a)
        print(json.dumps(rep, indent=1, default=str))
        return 0 if rep.get("ok") else 1
    if a.cmd == "run":
        from .worker import launch
        skip = {"--gpus", "--worker-offset", "--n-workers", "--max-restarts"}
        argv = list(sys.argv[2:] if argv is None else argv[1:])
        fwd, i = [], 0
        while i < len(argv):
            tok = argv[i]
            name = tok.split("=", 1)[0]
            if name in skip:
                i += 1 if "=" in tok else 2
                continue
            fwd.append(tok)
            i += 1
        return launch(a, fwd)
    if a.cmd == "worker":
        from .worker import Worker
        return Worker(a).run()
    if a.cmd == "status":
        from .worker import status
        print(json.dumps(status(a.out), indent=1))
        return 0
    if a.cmd == "split":
        from . import dataset, split
        rep = split.build(a.out, a.split, a.out_base, a.name or None, [int(x) for x in a.copies.split(",")],
                          a.check_frames, dataset.parse_path_map(a.path_map))
        print(json.dumps(rep, indent=1))
        return 0
    if a.cmd == "compare":
        from . import compare
        page = compare.build(a.out, a.page, [int(x) for x in a.copies.split(",")], a.n,
                             [k for k in a.episodes.split(",") if k] or None, a.title)
        print(page)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
