"""Render one or more clip folders with RobotDLSS and write videos.

    python examples/render_clip.py examples/lab_clip --out out --speed balanced
    python examples/render_clip.py clips/ep_000 clips/ep_001 clips/ep_002 --out out --speed fast

Each clip is written to <out>/<clip folder name>/<camera>.mp4 with a render_info.json next to it.
The model is loaded once.  With --speed fast, give clips of one layout (same picture size, same cameras, same number
and order of references): the first clip compiles for a few minutes, the others run at full speed.

The clip folder format is described in docs/inputs.md.
"""
import argparse
from pathlib import Path

from robotdlss import RobotDLSS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", help="clip folders")
    ap.add_argument("--out", required=True, help="output root folder")
    ap.add_argument("--speed", default="balanced", choices=["fast", "balanced", "exact", "reference"])
    ap.add_argument("--short-side", type=int, default=256, help="256 fastest; 384 / 512 sharper")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    ap.add_argument("--png", action="store_true", help="write PNG frames instead of mp4")
    args = ap.parse_args()

    model = RobotDLSS.from_pretrained(speed=args.speed)

    for clip_dir in args.clips:
        out_dir = Path(args.out) / Path(clip_dir).name
        if (out_dir / "render_info.json").is_file():          # finished earlier: makes the loop restartable
            print(f"skip {clip_dir}: {out_dir} is complete")
            continue
        frames, info = model.render_clip(clip_dir, str(out_dir), max_frames=args.max_frames, video=not args.png,
                                         short_side=args.short_side)
        shapes = {name: tuple(x.shape) for name, x in frames.items()}        # {camera: (T, h, w, 3)}
        print(f"{clip_dir} -> {out_dir}: {shapes}")
        print(f"  references used: {info['refs_used']}")
        print(f"  aligned frames:  {info['aligned']}")
        print(f"  in-fill share per camera: {info['infill_share']}")
        print(f"  {info['ms_per_camera_frame']} ms per camera-frame ({info['frames']} frames, "
              f"{info['padded_to']} rendered)")


if __name__ == "__main__":
    main()
