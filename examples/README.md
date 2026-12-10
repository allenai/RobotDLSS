# Examples

After this page you can run the example scripts and adapt the MuJoCo exporter to your scene.

| file | what it does | needs a GPU |
|---|---|---|
| `lab_clip/` | a small clip folder with references, ready to render; downloaded, not in git (below) | |
| `duobench/`, `g1/`, `aloha_rope/` | larger example scenes (bimanual with wrist cameras, humanoid, deformable rope), downloaded the same way; see [docs/examples.md](../docs/examples.md) | |
| [`render_clip.py`](render_clip.py) | renders one or more clip folders from Python and writes videos | yes |
| [`render_arrays.py`](render_arrays.py) | renders from numpy arrays with `View`, without writing a clip folder | yes |
| [`export_mujoco.py`](export_mujoco.py) | exports a MuJoCo model + qpos trajectory to a clip folder | no |

Run all commands from the repository root, inside the environment of the [quickstart](../docs/quickstart.md).

## Get the example clip

The clip is stored in the model repository on the Hugging Face Hub:

```bash
hf download allenai/RobotDLSS examples/lab_clip.tar --local-dir .
tar xf examples/lab_clip.tar -C examples/
```

This gives `examples/lab_clip/`: 3 cameras (`front` and `side` static, `gripper` moving), 32 frames at 25 fps,
896 x 512, OpenCV convention, and 8 references including aligned photos for the two static cameras. Read its
`clip.json` and `refs/refs.json` as templates.

The frames have a flat grey band along some edges (the widest is on the right and at the bottom of `front`). The scene
was calibrated to real camera images, and the band is the part of the frame that the real camera did not see. It has
id 255 and no depth, the aligned photos are grey there too, and the output keeps it. Your own simulator frames do not
need such a band.

## Render the example clip

```bash
robotdlss check examples/lab_clip
robotdlss render examples/lab_clip --out out/lab_clip --speed balanced
```

Or from Python:

```bash
python examples/render_clip.py examples/lab_clip --out out --speed balanced
```

Result: `out/lab_clip/front.mp4`, `side.mp4`, `gripper.mp4` (448 x 256 each) and `out/lab_clip/render_info.json`.

## Render from arrays

```bash
python examples/render_arrays.py --clip examples/lab_clip --out out/lab_clip_arrays --speed balanced
```

The script reads the arrays of the example clip from disk only to have data; the part to copy is the construction of
the `View` objects and the `render` call. Replace the loading code with your simulator's arrays.

## Export from MuJoCo

```bash
uv pip install mujoco
MUJOCO_GL=egl python examples/export_mujoco.py \
    --model scene.xml --qpos trajectory.npy --cameras front wrist \
    --robot-body link0 --object mug=10 --object bowl=11 \
    --width 640 --height 360 --fps 15 --refs my_refs --out my_clip --check-body mug
robotdlss check my_clip
```

- `trajectory.npy`: `(T, nq)` array of `qpos`, one row per frame to render.
- `--robot-body`: root body of the robot; its whole subtree gets id 1. Repeat for several robots.
- `--object NAME=ID`: a body and its subtree get this id (10..254). Repeat per object.
- `--refs`: a folder with `refs.json` ([docs/references.md](../docs/references.md)); copied into the clip.
- `--check-body`: projects that body's position into every camera and prints pixel, depth and id, as a test of the
  camera convention and depth.

Parts marked `ADAPT` in the script are the ones to change: how the state of each frame is set (qpos replay versus
stepping the physics with actions), and which geoms count as unmodelled background.

Then render:

```bash
robotdlss render my_clip --out out/my_clip --speed balanced
```

## Related pages

- Formats: [docs/inputs.md](../docs/inputs.md), [docs/references.md](../docs/references.md)
- API: [docs/python-api.md](../docs/python-api.md)
