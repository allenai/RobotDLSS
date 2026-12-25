# Tips and failure modes

After this page you can diagnose a bad render, choose resolution and speed settings, and set up a batch job.

The sections are ordered by how often the problem occurs and how much it costs. Work from the top.

## 1. Instance ids do not match

Symptom: an object takes the appearance of another object, or a generic appearance, although a reference shows it.

Cause: the object's number in the simulated `ids` differs from the number in the reference labels, two objects share
a number, or the robot is not `1`.

Fix: open `check.jpg` ([cli.md](https://allenai.github.io/RobotDLSS/docs/cli.md#robotdlss-check)). The same object must carry the same number in the top row
(simulated frame) and in the reference rows. Read the `note` lines of `robotdlss check`: `objects without a reference
(ids [...])` lists objects that no reference labels.

## 2. A visible object has no reference

Symptom: the object keeps a simulated or bland look, or its texture changes over time.

Fix: add a close-up (`crop` with `mask` + `iid`). The robot counts: without a reference with robot pixels labelled
`1`, the robot is rendered from the scene photos only. See [references.md](https://allenai.github.io/RobotDLSS/docs/references.md).

## 3. Depth in the wrong unit or of the wrong kind

Symptom: flat or warped surfaces, weak object boundaries; with ray distance, errors that grow towards the image
borders.

Fix: depth is planar z in metres. `robotdlss check` prints the range of frame 0 (`depth 0.45..2.10 m`) and flags
ranges that cannot be metres. Common sources: millimetres (ManiSkill), a raw `0..1` depth buffer, ray distance
(`distance_to_camera`). Run the projection test in [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#verify-the-camera).

## 4. Wrong camera convention

Symptom: none that is obvious. Single cameras render normally; cameras of one episode agree less on colours and
textures, and references with a camera help less.

Fix: there is no error message for this. Run the projection test in [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#verify-the-camera) for
every camera once per exporter. Do not trust field names: we have seen a matrix named `cam2world_gl` that held
OpenCV-axis poses.

## 5. Too few or conflicting references

Symptom: correct layout, but colours drift, surfaces flicker, or the scene looks like a blend of two rooms.

Fix: give 4 to 8 references that agree with each other. Remove photos that show another state of the scene (other
table cover, other lighting). Add the aligned frame for every static camera
([references.md](https://allenai.github.io/RobotDLSS/docs/references.md#the-aligned-frame-camera_of)); it is the largest single gain, about 2.5 dB PSNR in our
tests. `render_info.json` lists the references that were used (`refs_used`) and the aligned frames (`aligned`).

## 6. Resolution

`short_side=256` is the fastest setting and the one the speed numbers refer to (448 x 256 for 16:9 input).
`384` and `512` give sharper pictures at a higher cost per frame and more GPU memory. Guideline:

| use | `short_side` |
|---|---|
| training data for policies that resize images to 224 to 384 px | 256 |
| policy evaluation, videos for people | 384 or 512 |

The output size follows the input aspect, not the input size ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#output-size)). Upsample the
output yourself if your pipeline needs the original size.

## Batch rendering with `speed="fast"`

`fast` compiles a program for each new combination of picture size, number of cameras and reference layout. The first
clip of each combination takes a few minutes; later clips run at full speed. PyTorch also limits how many variants
one process may compile, about three in our runs. Keep one process on one layout:

- the same resolution (input aspect and `short_side`) for every clip;
- the same number of cameras, in the same order;
- the same number of references with the same kinds in the same order (we used a fixed set of 7);
- clip lengths padded to a multiple of 64 frames. `pad_to` does this by default with `fast`: the last frame is
  repeated and the padding is removed from the result.

Consequences:

- Padding is rendered. A 70-frame clip costs 128 frames. Cut episodes to lengths just below a multiple of 64, or
  split long ones at multiples of 64.
- `info["padded_to"]` is the rendered length; `info["ms_per_camera_frame"]` is measured over the padded length and
  includes warm-up on the first clip.
- Load the model once per process and loop over clips. Run one process per GPU.
- Mixed data: sort clips by layout and use one process per layout.
- A few clips or changing layouts: use `speed="balanced"` (seconds of warm-up, roughly 1.5x slower).
- Policies that read single frames do not need every frame. Rendering every second frame halves the cost; we did
  this for the MolmoSpaces dataset. Pass the true frame rate of the frames you render (`fps` or `times`).

Reference numbers on one H100 with `fast`, measured through `render()` on 128-frame clips with 8 reference photos:

| case | speed | peak GPU memory |
|---|---|---|
| one camera at 448 x 256, streamed video | 11.8 FPS (85 ms per frame) | 16.2 GiB |
| one camera at 448 x 256, independent frames | 14.9 FPS (67 ms per frame) | 16.2 GiB |
| three cameras rendered jointly at short side 256 | 56 ms per camera-frame (6.0 FPS of 3-camera frames) | 25.0 GiB |

`balanced` gives 8.4 FPS, 10.8 FPS and 82 ms per camera-frame for the same three cases. Streamed video includes the
long-term memory ([Long clips](#long-clips)); `memory=False` is about 5 to 10 % faster.
Higher resolution needs more memory (about 21 GiB for two cameras at short side 512).

These numbers do not include the input preparation on the CPU (image resize, surface normals from depth): about
26 ms per camera-frame for 896 x 512 inputs. The normals step uses up to 8 threads. If the simulator can render
normals, write them into the clip; the package then skips that step.

## Long clips

Frames are rendered as a stream. The first output frame is the anchor of the whole clip; every later frame reads
the anchor and the previous output, which keeps textures stable from frame to frame. On top of that, every camera
has a **long-term memory** (on by default, `memory=True`):

- While the clip streams, each camera stores some of its own output frames in a bank: one about every second, and
  one whenever the camera has turned by about 10 degrees or moved by about 25 cm since the last stored frame. The bank
  holds up to 32 frames; when it is full, older frames are thinned out, so it always spans the whole clip so far.
- Every frame reads the bank of its camera through a small learned reader (128 tokens) and a separate, learned gate
  in each attention layer. A region that leaves the view and comes back, or a static background over minutes, keeps
  the look it had earlier instead of drifting.
- The bank is read once per frame, at a fixed size. With `fast`, the memory made a 128-frame clip about 8 % slower
  and a 700-frame clip with a full bank about 20 % slower. With `speed="fast"` it does not change the compiled
  program between clips.

How to use it:

- **Render a long episode in one call.** The bank lives for one `render` call and starts empty in the next one.
  Splitting an episode into clips throws the memory away at every cut, and each clip starts again from the
  references, so the look can jump at the cut. With `fast` and `balanced`, inputs go to the GPU in chunks of 64
  frames and outputs go back to the host frame by frame, so GPU memory stays about the same for long clips; host
  memory holds the whole clip. Input preparation on the CPU grows with the clip (about 10 minutes for 2048 frames
  at 896 x 512); pass the simulator's normals, or inputs closer to the rendered size, to shorten it.
- Give every static camera an aligned frame. It ties the background to a fixed picture from the first frame on; the
  memory then keeps what the model added (for example in-filled regions) the same over time.
- `reanchor_every_s=N` (command line: `--reanchor-every-s N`) renders a new anchor every `N` seconds. Use it for long
  clips whose content changes a lot, for example a camera that moves to another part of the room. The bank is kept
  across re-anchors, so regions seen before keep their look; the appearance may still change slightly at a
  re-anchor frame.
- `memory=False` (command line: `--no-memory`) turns the memory off; each frame then reads only the anchor and the
  previous frame. Use it to compare, or for clips of a few seconds, where it makes little difference.
- `info["memory"]` (with `return_info=True`, and in `render_info.json`) lists per camera the times of the frames that
  were in the bank at the end of the clip.
- The memory keeps static content stable; it does not freeze moving content. Shadows and reflections that the moving
  robot casts still change from frame to frame, though less than in a real recording.
- `temporal=False` (command line: `--per-frame`) renders every frame on its own. It is slightly faster and it
  flickers on video. Use it for unordered image sets.

## Moving cameras

- Set `static=False` and give one pose per frame, `(T, 4, 4)`.
- A moving camera cannot have an aligned frame (`camera_of`). Its appearance comes from the scene photos and object
  close-ups, and from the other cameras of the same call.
- Render a wrist camera together with a static camera of the same episode, static camera first.
- If the first frame of a moving camera shows little of the scene (a wrist camera looking at the table), the anchor
  carries little information. Consider `reanchor_every_s`.

## Multi-camera

- Put all cameras of one episode into one `render` call (one clip folder). They attend to each other, which keeps
  an object's appearance the same in every view.
- 1 to 5 cameras per call; 5 cameras at short side 256 were tested on an 80 GB GPU. On smaller GPUs, render groups of
  cameras and keep the main static camera in each group.
- All cameras need the same number of frames and the same time stamps.
- Rendering a subset of the cameras with the same reference folder is fine: an aligned photo of a camera that is
  not in the call is used as a scene overview.
- Without camera poses the cameras still render together, but they agree less
  ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#without-camera-poses)).
- Poses must share one world frame. The first camera's pose at frame 0 is used as the origin internally.
- GPU memory grows with the number of cameras and with `short_side`.

## In-fill of unmodelled background

When the simulator models only the robot and the objects, mark everything else as in-fill: depth invalid and id 255
([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#in-fill)). The model paints those pixels from the references.

- Best: a static camera with an aligned frame that shows the real background from that viewpoint.
- Works: photos of the background from other viewpoints. The model moves the content across views; expect lower
  fidelity.
- Does not work: in-fill with no reference of that region. The model invents a background and it may change over
  time.
- Keep in-fill for what the simulator lacks. Pixels with valid depth and ids follow the simulated geometry more
  precisely.

## What the model cannot do

- **It follows the simulated geometry.** It does not add, remove or move objects. Something that is not in the
  simulated frame appears in the output only through in-fill, copied from a reference.
- **It copies the references.** Wrong or contradictory references give wrong output. It does not correct them.
- **Text and fine print** on objects may be blurred or garbled, most of all at `short_side=256`.
- **Transparent, reflective and deformable objects** are the weakest cases: glass, mirrors, liquids, cloth and rope
  depend on effects that depth and ids describe poorly.
- **Views far from the references**: sides of an object that no reference shows are guessed.
- **Lighting** is taken from the references. Moving lights and physically exact shadows are not modelled.
- **Unusual viewpoints and scenes** far from tabletop, household and lab manipulation may give lower quality.
- **Closed-loop use** (one frame at a time, as a policy acts): the public API renders whole clips. See
  [Not available yet](#not-available-yet).
- Outputs are not bit-identical across GPU models. The `fast` path matches the plain PyTorch path to about 54 dB
  PSNR or more on short clips; on long streamed clips the small differences add up (about 45 dB after 700 frames).

## Not available yet

- **A frame-by-frame online session with the full model** (planned): feed one simulated frame, get one rendered
  frame, with the temporal context kept between calls. This is what policy evaluation in a running simulator needs.
  The distilled models have it already: `open_stream` and `Stream.step`, one camera at a time
  ([distilled.md](https://allenai.github.io/RobotDLSS/docs/distilled.md#render-frame-by-frame)). With the full model, `render` takes whole clips. Two ways to
  work with that:
  - open-loop: record the episode in the simulator first, then render it as one clip;
  - closed-loop: call `render` once per step with one-frame views, `temporal=False` and `pad_to=0`. Frames are then
    independent, so expect flicker, and the references are processed again on every call.
- Other missing features are listed in [python-api.md](https://allenai.github.io/RobotDLSS/docs/python-api.md#not-available-yet).

## Judge the output quickly

1. **Side-by-side video.** Input left, output right, same size:

   ```python
   import cv2
   import numpy as np
   from robotdlss import load_clip
   from robotdlss.clip import write_video

   def fit(frames, h, w):
       """Centre-crop (T, H, W, 3) to the aspect of (h, w), then resize."""
       H, W = frames.shape[1:3]
       if W * h > H * w:
           cw = round(H * w / h)
           frames = frames[:, :, (W - cw) // 2:(W - cw) // 2 + cw]
       else:
           ch = round(W * h / w)
           frames = frames[:, (H - ch) // 2:(H - ch) // 2 + ch]
       return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])

   clip = load_clip("my_clip")
   view = clip.views[0]
   out = res[view.name]                               # res: the dictionary returned by render
   side = np.concatenate([fit(view.rgb, *out.shape[1:3]), out], axis=2)
   write_video("side_by_side.mp4", side, clip.fps)
   ```

2. **Layout.** Object and robot outlines must coincide in both halves in every frame. If they do not, the input
   arrays are inconsistent (depth or ids from another frame than the RGB).
3. **Static regions.** With a static camera, watch the table and the walls. They should not shimmer. A number for
   it: the mean absolute difference between consecutive output frames inside the background (`ids == 0`, resized to
   the output size); compare it with the same number for a real video of your camera.
4. **Identity.** Pause on a frame where every object is visible and compare each object with its close-up.
5. **First and last frame.** Compare them for a region that did not move. A visible change is drift
   ([Long clips](#long-clips)).
6. **`render_info.json`.** `refs_used`, `aligned`, `measured`, `refs_without_their_camera` and `infill_share` must match what
   you intended.
