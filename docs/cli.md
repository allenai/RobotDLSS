# Command line

After this page you can validate and render a clip folder from the shell and read every message the tool prints.

```text
robotdlss render <clip> --out <dir>     render a clip folder to <dir>/<camera>.mp4
robotdlss check  <clip>                 validate a clip folder without a GPU; writes <clip>/check.jpg
robotdlss info                          versions, GPU, the Hugging Face cache folder
```

`python -m robotdlss ...` is the same program. The clip folder is described in
[inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#the-clip-folder).

## `robotdlss render`

```bash
robotdlss render my_clip --out out/my_clip
```

| argument | default | meaning |
|---|---|---|
| `clip` | required | the clip folder |
| `--out DIR` | required | output folder |
| `--short-side N` | `256` | render resolution (256 fastest; 384 / 512 sharper) |
| `--speed {fast,balanced,exact,reference}` | `fast` | execution path ([python-api.md](https://allenai.github.io/RobotDLSS/docs/python-api.md#robotdlssfrom_pretrained)) |
| `--per-frame` | off | render every frame on its own (no temporal context) |
| `--no-memory` | off | do not use the long-term memory: each frame reads only the first and the previous output frame ([tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#long-clips)) |
| `--max-frames N` | `0` | read, check and render only the first `N` frames; `0` = all |
| `--png` | off | write PNG frames instead of mp4 |
| `--variant {full,distilled-l,distilled-m,distilled-s}` | `full` | the full model, or a distilled model: one camera at a time, frame by frame; needs depth and camera poses ([distilled.md](https://allenai.github.io/RobotDLSS/docs/distilled.md)) |
| `--model PATH_OR_ID` | `allenai/RobotDLSS` | local folder or Hub id of the RobotDLSS weights (a distilled variant reads its subfolder `<variant>/`) |
| `--flux PATH_OR_ID` | `black-forest-labs/FLUX.2-klein-4B` | local folder or Hub id of FLUX.2 [klein] 4B; not used by the distilled models |
| `--revision REV` | none | revision (branch, tag, commit) of the weights repository |
| `--device DEV` | `cuda` | torch device |
| `--max-refs N` | `8` | use at most this many references, in the order of `refs.json` |
| `--no-infill` | off | do not fill pixels without geometry from the references |
| `--no-aligned` | off | do not use same-camera photos (`camera_of`) as aligned frames |
| `--reanchor-every-s N` | none | render a new anchor frame every `N` seconds (full model only) |
| `--pad-to N` | 64 with `--speed fast`, else none | pad clips to a multiple of `N` frames; `0` = no padding |

What it does:

1. Runs the validation of `robotdlss check` on the frames it will render (without the sheet). With any `PROBLEM` it
   prints `fix the problems above (or see docs/inputs.md), then render again` and exits with code 1.
2. With `--speed fast`, prints
   `[robotdlss] speed fast: the first clip of a new picture size compiles for a few minutes (use --speed balanced for a quick test)`.
3. Loads the model. The first use downloads the model files.
4. Renders all cameras of the clip together (a distilled variant: one camera after another) and writes:
   - `<out>/<camera>.mp4` (H.264; needs PyAV, the extra `robotdlss[video]`), or with `--png` or without PyAV
     `<out>/<camera>/000000.png, ...`;
   - `<out>/render_info.json` (the `info` dictionary of [python-api.md](https://allenai.github.io/RobotDLSS/docs/python-api.md#robotdlssrender)). Check its
     `aligned` and `refs_without_their_camera` lists: a misspelt `camera_of` shows up in the second one.
5. Prints `[robotdlss] wrote <out>: {<camera>: [T, h, w, 3]}, <ms> ms per camera-frame (includes warm-up on the first clip)`.

Exit code 0 on success.

Examples:

```bash
robotdlss render examples/lab_clip --out out/test --speed balanced --max-frames 16 --png   # quick look
robotdlss render my_clip --out out/my_clip --short-side 512 --speed balanced               # sharper
robotdlss render my_clip --out out/my_clip_distilled --variant distilled-l                 # a distilled model
robotdlss render my_clip --out out/my_clip --speed balanced                               # long clip: one call, memory on
robotdlss render my_clip --out out/my_clip --speed balanced --reanchor-every-s 10          # long clip, content changes a lot
robotdlss render my_clip --out out/my_clip --model weights/robotdlss --flux weights/flux2-klein-4b   # offline
```

The default `--speed fast` compiles for a few minutes on the first clip of a process. Each `robotdlss render` call is
a new process, so use `--speed balanced` for single clips and the Python API with one long-lived process for batches
([tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#batch-rendering-with-speedfast)).

## `robotdlss check`

```bash
robotdlss check my_clip
```

| argument | meaning |
|---|---|
| `clip` | the clip folder |
| `--no-sheet` | do not write `check.jpg` |

No GPU and no model files are needed. It loads the whole clip, prints `note` and `PROBLEM` lines, writes
`<clip>/check.jpg`, and ends with `OK: 0 problem(s)` or `NOT OK: <n> problem(s)`. Exit code 0 when there is no
problem, 1 otherwise.

Example output:

```text
  note     2 camera(s), 96 frames, 15 fps, convention opengl
  note     camera front: depth 0.52..2.31 m, 0% without a hit
  note     camera front: ids [0, 1, 10, 11]
  note     camera wrist: depth 0.01..1.87 m, 3% without a hit
  note     camera wrist: nearest depth 6.2 mm (fine for a wrist camera; check the unit otherwise)
  note     camera wrist: ids [0, 1, 10, 11]
  wrote    my_clip/check.jpg (frame 0 of every camera with id outlines, then the references)
OK: 0 problem(s)
```

### `PROBLEM` lines (must be fixed)

| message | fix |
|---|---|
| `camera X: rgb must be (T, H, W, 3) uint8, got ...` | write 8-bit RGB frames |
| `camera X: depth (...) does not match rgb (...)` | depth must have the frame count and size of the RGB |
| `camera X: depth range A..B does not look like metres` | frame 0 has valid depth above 100 m or below 1 mm: convert to metres; set far or missing pixels to 0 |
| `camera X: depth has no valid pixel in frame 0` | depth is all 0 / inf / nan: wrong key, wrong unit or an empty buffer |
| `camera X: ids must be (T, H, W) uint8, got ...` | cast after mapping into 0..255 |
| `camera X: ids [...] are reserved (use 0 background, 1 robot, 10..254 objects, 255 unknown)` | move those objects to 10 or above |
| `camera X: a moving camera needs one cam_to_world per frame, (T, 4, 4)` | store a pose per frame, or set `"static": true` when the camera is fixed |
| `<clip>/refs/refs.json is missing: at least one reference photo is needed` | add references ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md)) |
| `refs.json lists no reference` | add at least one entry |
| `reference 'F': file not found` | path is relative to `refs/` |
| `reference F: kind must be frame \| overview \| crop \| isolated, got ...` | fix `kind` |
| `reference F: an object photo needs 'iid' and 'mask'` | add both for `crop` and `isolated` |
| `reference F: mask 'M' not found` / `iid_map 'M' not found` | fix the path |
| `reference F: camera_of 'C' is a moving camera (only a static camera can have an aligned photo; remove camera_of)` | remove `camera_of` and give the photo as `overview`, or set `"static": true` if the camera really is fixed |
| `reference F: a camera_of photo must have the camera's aspect ratio (WxH vs WxH)` | crop the photo to the camera's aspect ratio (within 1 %) and field of view |
| `reference F: give both 'K' and 'c2w' (...)` | a measured camera needs intrinsics and a pose ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md#photos-with-a-known-camera-k-c2w)) |
| `reference F: 'K' must be a 3 x 3 matrix (9 numbers)` / `'c2w' must be a 4 x 4 matrix (16 numbers)` / `'K' and 'c2w' must be finite numbers` | fix the numbers |
| `reference F: 'K' must be [[fx, s, cx], [0, fy, cy], [0, 0, 1]] with fx, fy > 0` | `K` is transposed or is not an intrinsics matrix |
| `reference F: the last row of 'c2w' must be [0, 0, 0, 1]` | `c2w` is transposed, or is a 3 x 4 matrix padded the wrong way |
| `reference F: the upper-left 3 x 3 block of 'c2w' must be a rotation (...)` | `c2w` is scaled or mirrored; a camera-to-world pose has a rotation with determinant +1 |
| `reference F: K / c2w need at least one camera of this clip with cam_to_world (...)` | give the clip's camera poses, or remove `K` and `c2w` |

### `note` lines (read and decide)

| message | meaning |
|---|---|
| `N camera(s), T frames, F fps, convention C` | summary; confirm the convention |
| `camera X: depth A..B m, P% without a hit` | range of valid depth in frame 0; compare with the real scene size |
| `camera X: nearest depth D mm (fine for a wrist camera; check the unit otherwise)` | valid depth below 1 cm in frame 0; expected only when something is right in front of the lens |
| `camera X: no depth (rendering works, geometry cues are weaker)` | export depth when you can; without depth there is also no in-fill for this camera |
| `camera X: ids [...]` | ids found in a sample of frames; confirm robot = 1 and one id per object |
| `camera X: no instance ids (references are matched by content only)` | export ids when you can |
| `camera X: no focal length (a 60 degree horizontal field of view is assumed)` | set `focal` in `clip.json` |
| `camera X: no cam_to_world (no camera rays)` | supported, weaker mode: no ray geometry across cameras and references; a static camera still uses its aligned frame ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#without-camera-poses)). Add poses when you know them |
| `N references: only the first 8 are used (order them by usefulness)` | reorder or remove entries |
| `reference F: no iid_map (the whole photo counts as unknown, id 255)` | add an id map to scene photos |
| `reference F: camera_of 'C' is not a camera of this clip [...]; it is used as a scene overview` | fine when you render a subset of the cameras with a shared reference folder; otherwise fix the camera name, because the photo is not used as an aligned frame |
| `reference F: measured camera (K, and c2w in the clip's convention 'C')` | the photo has a measured camera; confirm that `c2w` uses that convention |
| `reference F: K / c2w are not used (camera_of makes the photo the aligned frame of camera 'C')` | the aligned frame wins; remove `K` and `c2w`, or `camera_of` |
| `reference F: the principal point (X, Y) is far from the centre of the WxH photo; ...` | `K` is probably for another resolution: scale it with the photo |
| `reference F: the point that camera 'C' sees at the centre of frame 0 is behind this photo's camera; ...` | `c2w` is probably in the other axis convention; run the projection test of [references.md](https://allenai.github.io/RobotDLSS/docs/references.md#photos-with-a-known-camera-k-c2w) |
| `objects without a reference (ids [...]): they are rendered from the scene photos only` | add close-ups for these object ids |
| `reference ids [...] do not appear in the simulated frames that were checked` | a mislabelled reference, or an object that is not in this clip (object ids 10..254 only) |
| `no check sheet (...)` | the sheet could not be drawn; the reason is in brackets |

### What the check does not cover

- The axis convention of the camera poses. Run the projection test in [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#verify-the-camera). For
  `K` / `c2w` of reference photos there is only a rough test (a photo camera that faces away from the scene).
- Depth and ids beyond a sample: the depth range is read from frame 0, the ids from about 8 frames.
- Whether a `camera_of` photo is really pixel-aligned with its camera. Only the aspect ratio is tested; look at
  `check.jpg`.
- Whether references agree with each other.

### Reading `check.jpg`

- Top row: frame 0 of every camera. Each instance other than background (0) and unknown (255) has a coloured
  outline and its id number.
- Rows below: the first 8 references, four per row, with the outline of their mask or id map.

Confirm:

1. Outlines sit exactly on the robot and the objects in the simulated frames (ids belong to the same frame as the
   RGB).
2. The robot is `1` everywhere.
3. Each object has the same number in the simulated frame and in its references.
4. Masks cover the whole object and nothing else.
5. A `camera_of` photo shows the same viewpoint as the camera's frame above it.

## `robotdlss info`

```bash
robotdlss info
```

Prints the versions of `robotdlss`, Python and torch, whether CUDA is available, the name and memory of GPU 0, the
folder where model files are cached, and the versions of `diffusers`, `transformers`, `peft`, `safetensors`, `triton`
and `av`. Exit code 0.

```text
robotdlss 0.2.1, python 3.12.8
torch 2.13.0+cu129, cuda available True
gpu NVIDIA H100 80GB HBM3, 79 GiB
model files are cached under /home/me/.cache/huggingface/hub
diffusers 0.39.0
transformers 4.57.6
peft 0.21.0
safetensors ...
triton 3.7.1
av ...
```

The versions shown are the tested ones. `transformers` must be below 5. `av: not installed` only means that results
are written as PNG frames; any other `<package>: not installed` line means the installation is incomplete
([troubleshooting.md](https://allenai.github.io/RobotDLSS/docs/troubleshooting.md)).
