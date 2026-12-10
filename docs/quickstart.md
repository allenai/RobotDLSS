# Quickstart

After this page you have rendered the bundled example clip and one clip of your own simulated data.

Two ways: [with a coding agent](#with-a-coding-agent) or [by hand](#by-hand). Both use the same commands.

## With a coding agent

Give your agent (Claude Code or similar) this prompt, from the root of this repository:

```text
Read docs/quickstart.md in this repository and follow the instructions to render my first simulated clip with RobotDLSS.
```

The rest of this section is written for the agent. Execute the steps in order. Do not skip the checks.

1. **Check the machine.**

   ```bash
   nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
   python3 --version
   uv --version
   ```

   Needed: one NVIDIA GPU with at least 17 GiB of free memory (a 24 GB card or larger recommended), Linux, Python 3.10 or newer
   (3.12 is the tested version). If there is no GPU on this machine, stop and ask the user where GPU jobs run. Steps 7
   to 10 need no GPU and can be done first.

2. **Install.** From the repository root:

   ```bash
   uv venv --python 3.12
   source .venv/bin/activate
   uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
   uv pip install -e ".[video]"
   ```

   Without `uv`: `python3 -m venv .venv && source .venv/bin/activate`, then the same two installs with `pip`.
   The extra `video` adds PyAV for mp4 output. If the user's project already has an environment with torch 2.6 or
   newer, install into it instead: `uv pip install -e ".[video]"` from this folder, or
   `uv pip install "robotdlss[video] @ git+https://github.com/allenai/RobotDLSS"`.

3. **Hub access.** Nothing to do: the RobotDLSS weights and FLUX.2 [klein] 4B are public on the Hugging Face Hub and
   download on first use without a login. If the user wants a token (for higher download limits), they run
   `hf auth login` in their own terminal. Never ask the user to paste a token into the chat, and never write a token
   into a file.

4. **Check the installation.**

   ```bash
   python -m robotdlss info
   ```

   Expected: a `robotdlss 0.2.1` line, `torch 2.13... cuda available True`, a `gpu ...` line, the folder where
   model files are cached, and a version for `diffusers`, `transformers`, `peft`, `safetensors`, `triton` and `av`.
   The transformers version must be below 5. If a line says `not installed`, see
   [troubleshooting.md](https://allenai.github.io/RobotDLSS/docs/troubleshooting.md). Confirm that the cache folder has about 13 GB of free space.

5. **Download and render the example clip.** The clip is not in the git repository; it is stored in the model
   repository on the Hub.

   ```bash
   hf download allenai/RobotDLSS examples/lab_clip.tar --local-dir .
   tar xf examples/lab_clip.tar -C examples/
   python -m robotdlss check examples/lab_clip
   python -m robotdlss render examples/lab_clip --out out/lab_clip --speed balanced --png
   ```

   `examples/lab_clip/` holds 3 cameras (`front`, `side`, `gripper`), 32 frames at 25 fps, 896 x 512, and 8
   references, among them aligned photos for the two static cameras; its poses use the OpenCV convention. The output
   is 448 x 256 per camera.

   The first run downloads about 13 GB of model files (RobotDLSS weights, about 4.8 GB; FLUX.2 [klein] 4B transformer
   and VAE, about 8 GB). Use `--speed balanced` here: it warms up in seconds. The default `fast` compiles for a few
   minutes on the first clip and only pays off for batch rendering.

6. **Look at the output.** `--png` wrote `out/lab_clip/<camera>/000000.png ...` and `out/lab_clip/render_info.json`.
   Open the first and the last PNG of every camera and the matching input frames
   `examples/lab_clip/cameras/<camera>/rgb/`. Confirm: same layout as the input, and appearance taken from the photos
   in `examples/lab_clip/refs/`. The frames of this clip have a flat grey band along some edges (the widest is on the
   right and at the bottom of `front`). Those pixels are outside the real camera image that the scene was calibrated
   to: the input is grey there (id 255, no depth), the aligned photos are grey there, and the output keeps the band.
   Inside the band there must be no other grey or black regions. Then read `examples/lab_clip/clip.json` and
   `examples/lab_clip/refs/refs.json`: they are the templates for the next steps.

7. **Find out what the user's simulator can export.** Read the user's code before asking questions. You need, per
   camera and per frame: RGB (required), depth, instance segmentation, camera pose and focal length (all optional, all
   strongly recommended). The rules are in [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md), with recipes for MuJoCo, Isaac Lab and ManiSkill.
   For MuJoCo, start from [`examples/export_mujoco.py`](https://github.com/allenai/RobotDLSS/blob/main/examples/export_mujoco.py).

8. **Export one short episode** (30 to 100 frames, all cameras of the episode) to a clip folder `my_clip/` as
   described in [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md). Use `robotdlss.save_clip`.

9. **Prepare the references** in `my_clip/refs/` as described in [references.md](https://allenai.github.io/RobotDLSS/docs/references.md). Reference photos of
   the real scene, robot and objects can only come from the user: ask for them once, with the list of what is needed
   (one photo of the empty workspace per static camera, one close-up per object, one or two close-ups of the robot).
   Label them with masks and the same instance ids as the simulated frames, and write `refs.json`.

10. **Check the clip.**

    ```bash
    python -m robotdlss check my_clip
    ```

    Fix every line that starts with `PROBLEM`. Read every `note` line and decide whether it is intended. Then open
    `my_clip/check.jpg`: the top row is frame 0 of every camera with the instance outlines and id numbers, the rows
    below are the references with their outlines. Confirm that outlines sit on the robot and the objects, and that
    the same object carries the same number in the simulated frame and in the references.
    Also run the camera check of [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#verify-the-camera): a wrong axis convention does not raise an
    error and `check` cannot see it.

11. **Render a short test, look, then render everything.**

    ```bash
    python -m robotdlss render my_clip --out out/my_clip_test --speed balanced --max-frames 16 --png
    python -m robotdlss render my_clip --out out/my_clip --speed balanced
    ```

    Compare input and output frame by frame. Use the symptom table in [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md) when something looks wrong.
    Read `out/my_clip/render_info.json`: `refs_used` must list your references; `aligned` must list the photos you
    marked with `camera_of`, and none of them may appear under `refs_without_their_camera`; `infill_share` must be
    close to the share of the picture that your simulator does not model (0 when it models everything).

12. **Report to the user.** Show a side-by-side of input and output (snippet in
    [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#judge-the-output-quickly)), list what you assumed (camera convention, id assignment, which
    references were used), and state what would improve the result (for example a missing object close-up). For
    more than a few clips, switch to `speed="fast"` and follow the batch rules in
    [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#batch-rendering-with-speedfast).

## By hand

1. Install.

   ```bash
   git clone https://github.com/allenai/RobotDLSS.git
   cd RobotDLSS
   uv venv --python 3.12
   source .venv/bin/activate
   uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
   uv pip install -e ".[video]"
   python -m robotdlss info
   ```

2. Download the example clip from the model repository, render it and watch `out/lab_clip/front.mp4`,
   `side.mp4` and `gripper.mp4`.

   ```bash
   hf download allenai/RobotDLSS examples/lab_clip.tar --local-dir .
   tar xf examples/lab_clip.tar -C examples/
   robotdlss render examples/lab_clip --out out/lab_clip --speed balanced
   ```

3. Put your own episode into a clip folder. The layout:

   ```text
   my_clip/
     clip.json
     cameras/<name>/rgb/000000.png, 000001.png, ...
     cameras/<name>/depth.npz         key "depth"  (T, H, W) float32, metres
     cameras/<name>/ids.npz           key "ids"    (T, H, W) uint8
     cameras/<name>/cam_to_world.npy  (4, 4) or (T, 4, 4)
     refs/refs.json + photos, masks, id maps
   ```

   Details and exporters: [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md). Reference photos: [references.md](https://allenai.github.io/RobotDLSS/docs/references.md).

4. Check, look at `my_clip/check.jpg`, render.

   ```bash
   robotdlss check my_clip
   robotdlss render my_clip --out out/my_clip --speed balanced
   ```

5. The same from Python, without a clip folder:

   ```python
   from robotdlss import RobotDLSS, View, save_outputs

   model = RobotDLSS.from_pretrained(speed="balanced")
   views = [View(rgb=rgb, depth=depth, ids=ids, focal=fx, cam_to_world=c2w, static=True, name="front")]
   out, info = model.render(views, references="my_clip/refs", fps=15, convention="opengl", return_info=True)
   save_outputs(out, "out/my_clip", fps=15, info=info)
   ```

   Every parameter: [python-api.md](https://allenai.github.io/RobotDLSS/docs/python-api.md).

## Next

- Results look wrong: [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md).
- Errors: [troubleshooting.md](https://allenai.github.io/RobotDLSS/docs/troubleshooting.md).
- Thousands of episodes: [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#batch-rendering-with-speedfast).
- Long episodes (tens of seconds and more): [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#long-clips).
- A whole MuJoCo dataset in the MolmoSpaces layout: [rerender.md](https://allenai.github.io/RobotDLSS/docs/rerender.md).
