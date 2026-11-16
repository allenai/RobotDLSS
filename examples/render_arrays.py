"""Render from numpy arrays with RobotDLSS, without a clip folder.

    python examples/render_arrays.py --clip examples/lab_clip --out out/lab_clip_arrays --speed balanced

Get the example clip first (examples/README.md).  This script reads the arrays of a clip folder from disk only to
have data.  In your code the arrays come straight
from the simulator; copy the part between the two marker lines.

Array formats (docs/inputs.md):
    rgb           (T, H, W, 3) uint8
    depth         (T, H, W) float, metres along the optical axis (planar depth); 0 / inf / nan = no hit
    ids           (T, H, W) uint8: 0 background, 1 robot, 10..254 objects, 255 unknown
    focal         focal length in pixels of the W x H image (square pixels, principal point at the centre)
    cam_to_world  (4, 4) or (T, 4, 4) camera-to-world, metres, in the axis convention passed to render()
"""
import argparse
import json
from pathlib import Path

import numpy as np

from robotdlss import RobotDLSS, View, load_clip, save_outputs


def arrays_of_example(clip_dir: str) -> tuple:
    """Stand-in for your simulator: {camera name: dict of arrays}, the reference folder, fps, axis convention."""
    clip = load_clip(clip_dir)
    cameras = {}
    for v in clip.views:
        cameras[v.name] = dict(rgb=v.rgb, depth=v.depth, ids=v.ids, focal=v.focal, cam_to_world=v.cam_to_world,
                               static=v.static)
    return cameras, clip.references, clip.fps, clip.convention


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="examples/lab_clip", help="clip folder that supplies the example arrays")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", default="balanced", choices=["fast", "balanced", "exact", "reference"])
    ap.add_argument("--short-side", type=int, default=256)
    args = ap.parse_args()

    cameras, references, fps, convention = arrays_of_example(args.clip)

    # ------------------------------------------------------------------ copy from here
    model = RobotDLSS.from_pretrained(speed=args.speed)          # load once per process

    views = []
    for name, cam in cameras.items():                            # all cameras of ONE episode go into one call
        rgb = np.asarray(cam["rgb"])
        assert rgb.dtype == np.uint8 and rgb.ndim == 4 and rgb.shape[-1] == 3, "rgb must be (T, H, W, 3) uint8"
        views.append(View(
            rgb=rgb,
            depth=cam["depth"],                                  # None is allowed (then no in-fill for this camera)
            ids=cam["ids"],                                      # None is allowed
            focal=cam["focal"],
            cam_to_world=cam["cam_to_world"],                    # None is allowed
            static=cam["static"],
            name=name,
        ))

    frames, info = model.render(
        views,
        references=references,                                   # folder with refs.json (docs/references.md)
        fps=fps,                                                 # or times=<seconds per frame, length T>
        convention=convention,                                   # "opencv" or "opengl": check it, see docs/inputs.md
        short_side=args.short_side,
        return_info=True,
    )
    # ------------------------------------------------------------------ to here

    for name, x in frames.items():
        print(f"{name}: {x.shape} {x.dtype}")                    # (T, h, w, 3) uint8
    print(json.dumps(info, indent=1))
    save_outputs(frames, args.out, fps=fps, info=info)           # <out>/<camera>.mp4 + render_info.json
    print(f"wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
