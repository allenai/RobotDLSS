# Re-render a MuJoCo dataset

After this page you can turn a whole MuJoCo dataset in the MolmoSpaces layout into photorealistic videos with
RobotDLSS, check the result, and get a new split that training code can read like the original one.

The workflow lives in the folder `rerender/` of this repository and runs as `python -m rerender <command>` from the
repository root. It is derived from the pipeline we used to re-render a 13,590-episode dataset (2.0 M frames, 5
cameras, 2 appearance copies) on 64 H100s.

## What it does

Every episode of a MuJoCo dataset stores the full simulation state of every frame and the compiled model it was
recorded with. That is all RobotDLSS needs besides reference pictures, so nothing has to be simulated again:

1. **Replay.** For every frame, `mj_setState` and `mj_forward` restore the recorded state exactly. MuJoCo then renders,
   for every recorded camera, the planar depth in metres and the segmentation. A small rule table turns body names
   into RobotDLSS instance ids (robot 1, objects 10 and up, background 0). The RGB input is the recorded video itself.
2. **References.** For each episode and each *appearance copy*, the first frame of the recorded cameras and a few
   virtual close-ups of the task objects are edited into "photos" by
   [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). Every copy draws its own look
   (table, walls, floor, lighting, object colours) from a seed, so two copies of one episode look different but each
   copy is consistent. Automatic checks drop edits that moved the layout or disagree in colour. A photo of the real
   robot is added. The result is a normal reference folder ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md)).
3. **Rendering.** All cameras of the episode are rendered together in one streaming call with the long-term memory
   on, at short side 256, with `speed="fast"`.
4. **Writing.** The output is upsampled to the recorded size and written as H.264 with the recorded file names,
   frame counts and frame rate. The other files of the episode folder (h5, records, depth videos) are hard-linked.
5. **New split.** After the run, `python -m rerender split` writes split folders in the layout of the source split
   that point at the re-rendered episodes.

A local launcher runs one worker per GPU. Workers coordinate through files in the output folder, so a run can be
stopped, resumed after a crash, or spread over several machines that share a filesystem.

## The dataset format it reads

A **split folder**:

```text
<split>/split-manifest.json                 metadata; copied into the new split with a "rerender" block added
<split>/stats.json                          action / state statistics; copied unchanged
<split>/train/<key> -> <episode folder>     one link per episode
<split>/train/valid_trajectory_index.json   {"<key>": {"<key>/trajectories_<batch>.h5": {"traj_0": <frames>}}}
<split>/val/...                             the same for validation episodes
```

An **episode folder**:

| file | what is read |
|---|---|
| `trajectories_<batch>.h5` | `traj_0/obs/sensor_param/<camera>/{intrinsic_cv, extrinsic_cv, cam2world_gl}` per frame, `traj_0/obs/sensor_data/<camera>` (the video file name), `traj_0/obs_scene` (task description, `policy_dt_ms`), `traj_0/obs/agent/qpos` (frame count), `traj_0/obs/extra/robot_base_pose` |
| `trajectories_<batch>.yield.json` | which simulation seed was saved as `traj_0`, `traj_1`, ... |
| `episode_..._<camera>_<batch>.mp4` | the recorded RGB of every camera, one frame per h5 step |
| `extras/seed_<seed>/states.npz` | `states` (T, n): MuJoCo's full integration state per frame, `state_spec` |
| `extras/seed_<seed>/model.mjb.gz` or `model.mjb` | the compiled model of that episode |
| `extras/seed_<seed>/result.json` | `prompt`, `mujoco_version`, distractor categories (optional) |

Cameras: every camera that has both a `sensor_param` entry and a video (or the preset's list). The camera model must be
a centred pinhole with square pixels (`fx = fy`, principal point at the image centre); `check` verifies this. Cameras
may differ in resolution; each is replayed and written at the size of its recorded video.

If the links of a split point to a path that is mounted elsewhere on your machine, map the prefix with
`--path-map /old/prefix=/new/prefix`.

## Install

From a clone of this repository, in the environment where `robotdlss` is installed ([quickstart.md](https://allenai.github.io/RobotDLSS/docs/quickstart.md)):

```bash
pip install -e ".[video,rerender]"
pip install "mujoco==3.17.0"        # exactly the version in the episodes' result.json "mujoco_version"
```

- **MuJoCo version.** A binary `model.mjb` loads only in the MuJoCo version that wrote it. Install that version;
  `check` reports a mismatch with the `pip` line to fix it.
- **Headless rendering.** The replay renders off-screen with EGL: `export MUJOCO_GL=egl` on a machine with an NVIDIA
  GPU (the launcher sets it, with `MUJOCO_EGL_DEVICE_ID` for each worker's GPU). Without a GPU, `check` also runs
  with Mesa's software EGL (`MUJOCO_GL=egl EGL_PLATFORM=surfaceless`) or with `MUJOCO_GL=osmesa`, slowly.
- **FLUX.2 [klein] 4B, complete.** The reference edits need the full pipeline, including the text encoder (about 15
  GB in bf16 together), not only the parts the renderer downloads. It is fetched from the Hugging Face Hub on first use, or
  pass a local folder with `--editor`. Its licence is Apache-2.0.
- The extra `rerender` installs `h5py`; `video` installs PyAV, which writes the mp4 files.

## Step by step

Set two variables for the commands below:

```bash
SPLIT=/data/my-split           # the split folder
OUT=/data/my-split-rerender    # the output folder (new, on a filesystem every worker can write)
```

### 1. Check one episode (no GPU needed)

```bash
python -m rerender list  --split $SPLIT
python -m rerender check --split $SPLIT --out $OUT/_check
```

`check` replays the first, middle and last frame of an episode (the first one of the split, or `--episode <key>`)
and compares them with the recorded video. It prints JSON:

- `cameras`: per camera whether it is static, the axis convention found for its pose field, the focal length;
- `instances`: which bodies became objects, with their ids, roles and names;
- `nouns`: the words used for the object to move and the receptacle in the edit prompts;
- `alignment`: per camera the PSNR and edge recall of the replay against the recorded video. A correct replay gives
  about 30 to 37 dB and an edge recall of 0.97 or more (the replay uses MuJoCo's default lighting, so it is not
  identical to the recording);
- `problems`: anything that will make the run fail or look wrong.

Open `$OUT/_check/check.jpg`: per camera the recorded frame, the replayed frame, the instance ids and the depth. The
robot must be white-grey in the id picture, the objects coloured, the walls and floor black.

### 2. Look at the references of a few episodes

```bash
python -m rerender run --split $SPLIT --out $OUT --copies 0,1 --gpus 0 --max-episodes 4 --refs-only
```

`--refs-only` writes the reference folders to `$OUT/_side/copy<k>/<key>/` and renders nothing. Look at a few of them:
three scene frames with the copy's look, three object close-ups, one robot photo. `refs.json["record"]` lists the
look that was drawn and every check result.

### 3. Smoke test: a few episodes on one GPU

```bash
python -m rerender run --split $SPLIT --out $OUT --copies 0,1 --gpus 0 --max-episodes 4 --refs-from $OUT/_side
python -m rerender compare --out $OUT --page $OUT/_compare --copies 0,1
```

`--refs-from $OUT/_side` reuses the references of step 2 (the same four episodes: the episode order is fixed);
leave it out to make them in the same run. The first
episode takes a few minutes longer: `speed="fast"` compiles its programs once per process. Open
`$OUT/_compare/index.html` in a browser: per episode one video with a row per camera and a column per version
(recorded, copy 0, copy 1), and the references each copy used.

### 4. The full run

```bash
python -m rerender run --split $SPLIT --out $OUT --copies 0,1 --gpus all
```

- **Progress:** `python -m rerender status --out $OUT` (finished episodes, frames, failures, speed). Per episode:
  `$OUT/_done/<key>.json` (timings, references, render info); logs in `$OUT/_logs/worker<i>.log`.
- **Stop:** `touch $OUT/_control/STOP`. Every worker finishes its current episode and exits. Delete the file to
  continue later with the same command.
- **Resume:** run the same command again. Finished episodes are skipped; an episode that was in progress when a
  worker died is claimed again. The launcher also restarts a worker process that crashed (`--max-restarts`, default
  3).
- **Failures:** `$OUT/_failed/<key>.json` holds the last traceback. An episode is attempted `--tries` times (default
  2). To retry failures after fixing the cause, delete their files in `_failed/` and run again, or pass
  `--episodes k1,k2`.

### 5. The new split

```bash
python -m rerender split --out $OUT --split $SPLIT --out-base /data --name my-split-rerender --copies 0,1
```

This writes `/data/my-split-rerender-c0`, `-c1` (one per copy) and `-all` (both copies; link names end in `__c0`,
`__c1`). Each has `train/` and `val/` with one link per finished episode, `valid_trajectory_index.json`, the source
`stats.json` (actions and states are unchanged) and `split-manifest.json` with a `rerender` block that lists
missing episodes. It also decodes the videos of 20 random episodes and compares their frame counts with the h5.

## Output layout

```text
$OUT/copy<k>/<key>/                 re-rendered videos (recorded names, frame counts, frame rate) + linked h5,
                                    records and videos that were not re-rendered (e.g. depth videos)
$OUT/_side/copy<k>/<key>/           the reference folder of that copy (refs.json + pictures)
$OUT/_done/<key>.json               one record per finished episode
$OUT/_failed/<key>.json             the last error of an episode
$OUT/_claims/  _logs/  _qa/  _control/STOP
```

`--files copy` copies instead of hard-linking (hard links need the same filesystem). `--link-extras` also links
`extras/` (states and model), for consumers that need them.

## Your own dataset: presets and instance ids

Which cameras are rendered and how bodies become instance ids is set by a preset, a small JSON file. The built-in
`molmospaces` preset (`rerender/presets/molmospaces.json`) covers MolmoSpaces task scenes:

```json
{
  "name": "molmospaces",
  "cameras": ["droid_shoulder_light_randomization", "wrist_camera_zed_mini", "randomized_zed2_analogue_1",
              "randomized_zed2_analogue_2", "randomized_gopro_analogue_1"],
  "scene_views": ["droid_shoulder_light_randomization", "randomized_gopro_analogue_1",
                  "randomized_zed2_analogue_1", "randomized_zed2_analogue_2"],
  "ids": [
    {"match": "^robot_0/", "id": 1, "role": "robot"},
    {"match": "^target_object/", "id": 10, "role": "pickup"},
    {"match": "^support_object/", "id": 11, "role": "receptacle"},
    {"match": "^support_object_(\\d+)/", "id": 11, "add_group": 1, "role": "object"},
    {"match": "^workspace_table/", "id": 40, "role": "support"}
  ],
  "default_id": 0,
  "robot_description": "The robot is a real white Franka Panda arm with a black Robotiq two-finger gripper.",
  "robot_photos": "robot_photos/franka_robotiq"
}
```

| key | meaning |
|---|---|
| `cameras` | cameras to render, in this order (the first one's pose at frame 0 is the world origin of the model); `null` = every camera with a video |
| `scene_views` | static cameras whose first frame may become a scene reference; `null` = every static camera |
| `ids` | rules matched against each geom's **root body** name; the first match wins. `id` is the RobotDLSS id; `add_group: n` adds the number captured by regex group `n` (numbered bodies). `role`: `robot`, `pickup` (the object the task moves), `receptacle`, `object`, `support` (the surface the objects stand on; its colour is kept equal across the scene references) |
| `default_id` | id of every other body: `0`, modelled background |
| `near_m`, `far_m` | depth clip planes in metres (default 0.005 and 80) |
| `robot_description` | one sentence about the robot for the edit prompts |
| `robot_photos` | the default robot photo folder ([References](#references)), relative to the preset file or to `rerender/`; leave it out for none |

Write your own file and pass it with `--preset my_preset.json`. Run `check` until `instances` lists the right bodies
and `check.jpg` shows the robot and objects in the id picture.

Object names in the prompts come from `--categories ids.json` (`{"<asset uid>": "<category>"}`, the uid being the
last part of the root body name) when you have such a table, else from the task prompt ("put the apple on the book":
the first "the X" is the object to move, the last "the Y" the receptacle).

## References

Each copy gets seven references of fixed sizes, so that `speed="fast"` compiles one program for every episode:

| # | reference | how it is made |
|---|---|---|
| 1-3 | scene frames | the first frame of three static cameras, edited by FLUX.2 [klein]: the first with the full look prompt, the others with the first edit as a second input image ("same room, same materials"). Each carries the simulated id map and is the aligned frame (`camera_of`) of its camera |
| 4-6 | object close-ups | virtual cameras aimed at the object to move, the receptacle and the nearest other object, edited one by one, cut to a square around the object, with its mask and id |
| 7 | robot | one of the robot photos, cut to the robot and padded to a square, with its mask and id 1 |

Checks, recorded in `refs.json["record"]`:

- **Layout:** the share of the simulated view's edges that are still present in the edit (edge recall, 4 px
  tolerance). A scene frame below 0.45 loses its id map; a close-up below 0.55 is edited again with another seed, then
  dropped.
- **Table colour:** the support surface must have the same chroma in all scene frames (median CIELAB a\*b\*
  distance at most 20). A frame that still disagrees after two re-edits is replaced by the first frame again.
- **Object colour:** each close-up must match the same object in the scene frames (chroma at most 20, lightness at
  most 35 apart). A close-up that fails is replaced by a cut of the object from the scene frame where it is largest.

**Robot photos.** The robot reference is a real photo of the robot. The `molmospaces` preset uses two photos that
ship with the workflow, `rerender/robot_photos/franka_robotiq/`: a real Franka Research 3 arm with a Robotiq 2F-85
gripper, the robot of the MolmoSpaces scenes. Each copy uses one of them, chosen by its seed. If your robot looks
different, give a folder in the same format with photos of yours:

```text
my_robot_photos/
  refs.json            {"refs": [{"file": "arm_left.jpg", "kind": "crop", "mask": "arm_left_mask.png", "iid": 1},
                                 {"file": "arm_top.jpg", "kind": "crop", "mask": "arm_top_mask.png", "iid": 1}]}
  arm_left.jpg, arm_left_mask.png, ...
```

and pass `--robot-refs my_robot_photos/`, or set `robot_photos` in your preset. Two to four photos of the arm and
gripper from different sides, in a pose similar to the episodes, with single-channel PNG masks (255 on the robot).
Photos labelled with an `iid_map` (robot pixels 1) also work. With `--robot-refs none`, or a preset without
`robot_photos`, the robot reference is a cut of the robot from the edited scene frame where it is largest. That keeps
every episode renderable, but an edited robot is often wrong in detail; real photos give a more faithful robot.

**Reusing references.** `--refs-from <dir>` reads `<dir>/copy<k>/<key>/refs.json` instead of generating, for example
to re-render with a newer model and the same look, or with references you made yourself.

**Seeds.** All draws are seeded by the episode key and the copy number, so a re-run makes the same references.
`--seed-salt <text>` changes every draw at once.

## Running on a cluster

All coordination goes through the output folder, so any scheduler works as long as every machine sees the same
`$OUT` and the dataset. Two ways:

- **One launcher per machine.** On machine `m` of `M`, each with `G` GPUs:

  ```bash
  python -m rerender run --split $SPLIT --out $OUT --copies 0,1 --gpus all \
      --worker-offset $((m * G)) --n-workers $((M * G))
  ```

- **One worker per GPU**, started by the scheduler (for example one task per GPU), each with its own index `w`:

  ```bash
  CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_EGL_DEVICE_ID=<gpu> MUJOCO_GL=egl \
      python -m rerender worker --split $SPLIT --out $OUT --copies 0,1 --worker $w --n-workers $N
  ```

Worker indices only spread the starting points over the episode list; claims prevent double work. Jobs can be added,
preempted and restarted at any time: a claim older than `--stale-h` hours (default 3) is taken over, and a restarted
worker with the same index frees its own claims at once. If your jobs are preemptible, let the scheduler retry them.

## Speed and cost

Measured on the 13,590-episode run (H100 80 GB, 5 cameras rendered together at short side 256, upscaled to
640 x 368, two copies, `speed="fast"`):

| what | number |
|---|---|
| rendering | 45 to 47 ms per camera-frame (median 45.2, 90th percentile 47.4) |
| replay (EGL on the same GPU) | about 4.4 ms per camera-frame and buffer |
| references | 2 to 4 s per copy (seven FLUX.2 [klein] edits plus checks) |
| whole run | 2.0 M frames x 5 cameras x 2 copies in about 430 GPU-hours, 6.6 hours on 64 H100s |
| output | about 16 GiB of H.264 (crf 23) per copy |

The workflow in this repository, run on four episodes of that dataset (128 to 711 frames) on one H100:

| what | number |
|---|---|
| loading RobotDLSS and the image editor | about 35 s per worker |
| first episode of a worker | 2 to 5 minutes longer (compilation) |
| rendering | 47 to 51 ms per camera-frame |
| input preparation inside `render` (normals, packing) | 18 to 28 ms per camera-frame, on the CPU |
| references | 2 to 4 s per copy |
| peak GPU memory | 45 GiB (RobotDLSS and the image editor in one process) |

Rendering and input preparation run one after the other in the worker's main thread; replay, step-0 views and
video writing run in parallel threads. Episodes are padded to a multiple of 64 frames, and the padding is rendered
too: a 70-frame episode costs 128 frames. Plan GPU time from the padded frame count: padded frames x cameras x copies
x about 75 ms (rendering plus preparation), plus a few seconds per episode and copy for references. Use 80 GB GPUs.

## Known issues and what is handled

- **Camera field names.** In MolmoSpaces h5 files the field `cam2world_gl` holds OpenCV axes (+y down, +z forward),
  not OpenGL. The workflow compares it with `extrinsic_cv` per camera and uses the convention it finds (`check`
  prints it as `pose_field`). Without `extrinsic_cv`, declare it with `--pose-convention opencv|opengl`.
- **Multisampling in segmentation.** GPU EGL renders with 4x MSAA by default, which blends segmentation colours at
  object edges into wrong geom ids. The replay turns multisampling off.
- **MuJoCo version.** See [Install](#install).
- **Long episodes and GPU memory.** Inputs move to the GPU in chunks of 64 frames and outputs return to the host frame
  by frame, and the renderer's memory is released after every episode; a 711-frame episode with 5 cameras peaked at
  45 GiB like the short ones. If a worker still runs out of memory on very
  long episodes, `--recycle-after-frames 448` restarts the worker process after any episode of 448 or more padded
  frames.
- **First episode of every worker is slow.** `speed="fast"` compiles for a few minutes; the fixed seven-reference
  layout keeps it to once per process.
- **Edits that change the scene.** The image editor sometimes moves or invents objects. The layout check catches most
  of it; look at a sample of `_side/` folders, or at the compare page, before training on a new dataset.
- **Videos are compressed.** Outputs are H.264 at crf 23 (`--crf` to change). The recorded RGB is read from the
  compressed recordings too.
