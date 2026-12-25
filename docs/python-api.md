# Python API

After this page you can call every public function of the `robotdlss` package with the right arguments.

```python
from robotdlss import RobotDLSS, View, Stream, render_size, Clip, load_clip, save_clip, save_outputs, __version__
```

Version documented here: `0.3.0`. Array formats and conventions are defined in [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md); this page
lists signatures and behaviour.

## `View`

One camera of a simulated clip.

```python
@dataclasses.dataclass
class View:
    rgb: np.ndarray
    depth: np.ndarray | None = None
    normal: np.ndarray | None = None
    ids: np.ndarray | None = None
    focal: float | None = None
    cam_to_world: np.ndarray | None = None
    static: bool = False
    name: str | None = None
```

| field | value |
|---|---|
| `rgb` | `(T, H, W, 3)` uint8: the simulator's colour render |
| `depth` | `(T, H, W)` float, metres along the optical axis (planar depth, not ray length); `0`, `inf` or `nan` where nothing was hit. Optional, strongly recommended |
| `normal` | `(T, H, W, 3)` unit surface normals in camera space, in the axis convention given to `render`. Optional: computed from `depth` when missing; used only together with `depth` |
| `ids` | `(T, H, W)` uint8 instance ids: `0` modelled background, `1` robot, `10..254` one id per object, `255` unknown (`2..9` reserved). Optional |
| `focal` | focal length in pixels of the given image size (square pixels, principal point at the centre). When `None`, a 60 degree horizontal field of view is assumed |
| `cam_to_world` | `(4, 4)` or `(T, 4, 4)` camera-to-world matrix in the axis convention given to `render`. Optional: without it the view has no camera rays (a static camera can still use an aligned reference photo); see [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#without-camera-poses) |
| `static` | `True` when the camera does not move during the clip |
| `name` | camera name; a reference with `"camera_of": <name>` is treated as taken by this camera. Default: `camera0`, `camera1`, ... by position |

## `RobotDLSS.from_pretrained`

```python
@classmethod
def from_pretrained(cls, model: str = hub.MODEL_REPO, flux: str = hub.FLUX_REPO, device: str = "cuda",
                    speed: str = "fast", revision: str | None = None, log=print,
                    variant: str = "full") -> "RobotDLSS"
```

Loads the renderer. Load it once per process; each `render` call is one clip.

| parameter | meaning |
|---|---|
| `model` | Hub repository id or local folder of the RobotDLSS weights (`config.json`, `model.safetensors`). Default `"allenai/RobotDLSS"` |
| `flux` | Hub repository id or local folder of FLUX.2 [klein] 4B in diffusers layout (`transformer/`, `vae/`, `scheduler/`). Default `"black-forest-labs/FLUX.2-klein-4B"`. The text encoder is not needed |
| `device` | torch device string. Default `"cuda"` |
| `speed` | execution path, see below. Default `"fast"` |
| `revision` | Hub revision (branch, tag or commit) of `model`. Not applied to `flux` |
| `log` | function that receives progress lines. Default `print` |
| `variant` | `"full"` (the full model, default) or a distilled model: `"distilled-l"`, `"distilled-m"`, `"distilled-s"` (large, medium, small; [distilled.md](https://allenai.github.io/RobotDLSS/docs/distilled.md)). A distilled variant loads the subfolder `<variant>/` of `model` (a Hub id, a local copy of the repository, or the variant's folder itself); `flux` is not used |

| `speed` | what it does | when to use |
|---|---|---|
| `"fast"` | CUDA graphs + `torch.compile`. Highest throughput; the first clip of every new picture size and camera / reference layout compiles for a few minutes | batch rendering |
| `"balanced"` | CUDA graphs only: a few seconds of warm-up per new size, about 1.5x slower than `"fast"` | first tests, few clips, changing layouts |
| `"exact"` | caches only, eager PyTorch | debugging |
| `"reference"` | the plain PyTorch model (slowest) | debugging |

For the distilled variants the speeds mean: `"fast"` the whole frame compiled and replayed as one CUDA graph, FP8 on
GPUs of compute capability 8.9 or newer, TensorRT for the small convolutional networks when the `tensorrt` extra is
installed; `"balanced"` one CUDA graph per frame; `"exact"` eager bfloat16; `"reference"` eager float32 (also on the
CPU, for tests) ([distilled.md](https://allenai.github.io/RobotDLSS/docs/distilled.md#speed-settings)).

Raises `ValueError` for an unknown `speed` or `variant`, `FileNotFoundError` when model files are missing.
Attributes of the returned object: `speed` (str), `variant` (str), `device` (`torch.device`), `meta` (dict of
metadata stored in the weights file).

```python
model = RobotDLSS.from_pretrained(speed="balanced")
model = RobotDLSS.from_pretrained("weights/robotdlss", "weights/flux2-klein-4b", speed="fast")   # local folders
model = RobotDLSS.from_pretrained(variant="distilled-l")                                         # a distilled model
```

## `RobotDLSS.render`

```python
def render(self, views: list, references: str, fps: float | None = None, times=None, short_side: int = 256,
           temporal: bool = True, convention: str = "opencv", max_refs: int = 8, aligned: bool = True,
           infill: bool = True, reanchor_every_s: float | None = None, pad_to: int | None = None,
           on_frame=None, return_info: bool = False, memory: bool = True)
```

Renders one clip. All views of one call are rendered together and attend to each other: pass the cameras of one
episode in one call.

| parameter | meaning |
|---|---|
| `views` | list of `View`, 1 to 5 cameras (5 tested on an 80 GB GPU), all with the same number of frames `T`; names must be unique |
| `references` | path of a folder with `refs.json` and the reference photos ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md)) |
| `fps` | frame rate in Hz. Give `fps` or `times`; with neither, 10 fps is assumed |
| `times` | time of every frame in seconds, length `T`; takes precedence over `fps` |
| `short_side` | render resolution, a multiple of 16. `256` is the training resolution and the fastest; `384` and `512` are sharper and cost more per frame |
| `temporal` | `True`: frames are rendered as a stream; each frame reads the first output frame and the previous one, which keeps textures stable over time. `False`: every frame on its own |
| `memory` | with `temporal=True`: the long-term memory. Every camera keeps a bank of its own earlier output frames (one stored about every second, or when the camera has turned or moved noticeably; up to 32, older ones thinned out), and every frame reads it, so a region that comes back into view looks as it did before. The bank lives for one call: render a long episode in one call ([tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#long-clips)). `False`: only the first and the previous output frame are read |
| `convention` | axis convention of `cam_to_world`, `normal` and the `c2w` of reference photos with a measured camera (`refs.json` `K` / `c2w`): `"opencv"` (+x right, +y down, +z forward) or `"opengl"` (+x right, +y up, looking along -z; MuJoCo's `cam_xmat`) |
| `max_refs` | at most this many references are used, in the order of `refs.json`. Default 8; the model was trained with up to 8 |
| `aligned` | use a same-camera reference (`camera_of` in `refs.json`) as the aligned frame of that view |
| `infill` | pixels without geometry and without an instance id (depth invalid and id 255) are filled in from the references. Applies only to views that have `depth`; a view without depth is never in-filled |
| `reanchor_every_s` | render a new anchor frame every N seconds (long clips whose content changes a lot). Default `None`: one anchor per clip |
| `pad_to` | pad the clip to a multiple of this many frames by repeating the last frame, so that clips of different lengths reuse one compiled program. Default: 64 with speed `"fast"`, otherwise no padding. `0` disables padding. Padded frames are rendered and then dropped |
| `on_frame` | optional callback `on_frame(t)`, called after frame index `t` is rendered (padded frames included). Use it for progress reporting |
| `return_info` | `True`: return `(frames, info)` instead of `frames`; `info` is a dictionary with picture sizes, references used, aligned frames and timings |

Returns `{view name: (T, h, w, 3) uint8}`. `h = short_side` for landscape pictures; the other side follows the input
aspect; both are multiples of 16 ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#output-size)). With `return_info=True` the second value is a
dictionary:

| key | value |
|---|---|
| `buckets` | list of `[h, w]` render sizes, one per distinct size |
| `refs_used` | file names of the references that were used, in order |
| `aligned` | file names of the references used as aligned frames |
| `measured` | file names of the references with a measured camera (`K` and `c2w` in `refs.json`) |
| `refs_without_their_camera` | file names of references whose `camera_of` names a camera that is not in this call, or a moving camera; they were used as scene overviews |
| `groups` | group index of every used reference (0 = scene overviews; one group per object id) |
| `infill_share` | per view, the fraction of pixels marked for in-fill; `0.0` for a view without depth (empty list with `infill=False`) |
| `frames` | `T` |
| `padded_to` | number of frames that were rendered |
| `prepare_s` | seconds spent building the inputs |
| `render_s` | seconds spent rendering, including warm-up or compilation |
| `ms_per_camera_frame` | `render_s` per rendered camera-frame, in milliseconds (padded length) |
| `memory` | `{"used": bool, "cameras": {name: {"entries": n, "times": [...]}}}`: whether the long-term memory was on, and per camera the frames in its bank at the end of the clip (their times in seconds) |

With a distilled variant, `render` renders the views one after another, each streamed frame by frame (no joint
attention between cameras); every view needs `depth` and `cam_to_world`; `normal`, `pad_to` and the padding are not
used (`padded_to` equals `frames`); `temporal=False` renders every frame without context and memory;
`reanchor_every_s` raises `ValueError`. `info` has the extra key `variant`.

Raises `ValueError` when views differ in length, view names repeat, `cam_to_world` has a wrong shape, or
`convention` is unknown.

```python
out, info = model.render(
    views=[View(rgb=rgb_f, depth=depth_f, ids=ids_f, focal=611.2, cam_to_world=c2w_f, static=True, name="front"),
           View(rgb=rgb_w, depth=depth_w, ids=ids_w, focal=462.0, cam_to_world=c2w_w, static=False, name="wrist")],
    references="my_clip/refs", fps=15, convention="opengl", short_side=256, return_info=True)
front = out["front"]          # (T, 256, 448, 3) uint8 for 16:9 input
```

## `RobotDLSS.open_stream`

```python
def open_stream(self, references: str, focal: float | None = None, static: bool = False, name: str = "camera0",
                convention: str = "opencv", short_side: int = 256, memory: bool = True, max_refs: int = 8,
                aligned: bool = True, infill: bool = True, output: str = "numpy") -> Stream
```

Starts a frame-by-frame session of ONE camera. Distilled variants only (`ValueError` with the full model). The
parameters mean what they mean for `View` and `render`; `focal` is in pixels of the frames passed to `step`.
`output`: `"numpy"` returns frames as NumPy arrays, `"torch"` as uint8 tensors on the GPU. A model renders one
stream at a time: opening a new stream ends the previous one, whose `step` then raises `RuntimeError`.

## `Stream`

```python
class Stream:
    size: tuple | None          # (h, w) output size, known after the first step
    info: dict | None           # references used, aligned frames, ... (set by the first step)
    frames: int                 # frames rendered so far

    def step(self, rgb, depth, ids=None, cam_to_world=None, time: float | None = None)
    def memory_times(self) -> list
    def close(self) -> None
```

`step` renders one frame and returns `(h, w, 3)` uint8 at once. The first call starts the clip: the references are
prepared against that frame and it becomes the anchor.

| parameter | meaning |
|---|---|
| `rgb` | `(H, W, 3)` uint8 (or a `(3, H, W)` / `(H, W, 3)` tensor) |
| `depth` | `(H, W)` planar depth in metres; required |
| `ids` | `(H, W)` uint8 instance ids, or `None` |
| `cam_to_world` | `(4, 4)` camera-to-world in the session's `convention`; required |
| `time` | the frame's time in seconds; default frame index / 30. The memory decides when to store a frame from these times |

NumPy inputs of any size are centre-cropped to the output aspect ratio and resized on the CPU (as `render` does).
Torch tensors are used as they are, on their device, and must already have the output size
(`render_size(H, W, short_side)`); otherwise `step` raises `ValueError`. `memory_times()` returns the times of the
frames in the camera's long-term memory bank.

```python
stream = model.open_stream("my_scene/refs", focal=611.2, name="front", convention="opengl", output="torch")
frame = stream.step(rgb_gpu, depth_gpu, ids_gpu, c2w_gpu, time=t)    # (h, w, 3) uint8 on the GPU
```

## `render_size`

```python
def render_size(height: int, width: int, short_side: int = 256) -> tuple
```

The output size `(h, w)` for an input picture: the short side is `short_side`, the long side follows the aspect
ratio, rounded to a multiple of 16. `render_size(512, 896)` is `(256, 448)`.

## `RobotDLSS.release`

```python
def release(self) -> None
```

Returns the GPU memory of the last clip to the driver; the model and the compiled programs stay loaded. `render`
already frees a clip's inputs and outputs when it ends, but PyTorch keeps the freed memory cached for the next clip.
Call `release()` between long clips when another program on the same GPU needs that memory.

## `RobotDLSS.render_clip`

```python
def render_clip(self, clip_dir: str, out_dir: str | None = None, max_frames: int = 0, video: bool = True, **kw)
```

Loads a clip folder, renders it and, with `out_dir`, writes the result.

| parameter | meaning |
|---|---|
| `clip_dir` | a clip folder ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#the-clip-folder)) |
| `out_dir` | when given: `<out_dir>/<camera>.mp4` per camera (or PNG frames) and `<out_dir>/render_info.json` |
| `max_frames` | render only the first `max_frames` frames; `0` = all |
| `video` | `True`: mp4; `False`: PNG frames in `<out_dir>/<camera>/000000.png ...` |
| `**kw` | passed to `render`: `short_side`, `temporal`, `memory`, `max_refs`, `aligned`, `infill`, `reanchor_every_s`, `pad_to`, `on_frame` |

Always returns `(frames, info)` as `render` with `return_info=True`. `times` and `convention` are taken from
`clip.json`. Passing `times`, `convention` or `return_info` raises
`TypeError: render_clip takes [...] from the clip folder; do not pass them`.

```python
res, info = model.render_clip("my_clip", "out/my_clip", short_side=384)
```

## `load_clip`

```python
def load_clip(clip_dir: str, max_frames: int = 0) -> Clip
```

Reads a clip folder into memory. `max_frames`: read only the first frames (`0` = all). Raises `ValueError` when
`clip.json` has another `format` or cameras differ in frame count, `FileNotFoundError` when a camera has neither
`rgb/` nor `rgb.mp4`.

```python
@dataclasses.dataclass
class Clip:
    views: list             # list of View, in the order of clip.json
    references: str         # "<clip_dir>/refs"
    fps: float
    times: np.ndarray       # (T,) seconds
    convention: str         # "opencv" or "opengl"
    meta: dict              # the parsed clip.json
```

## `save_clip`

```python
def save_clip(clip_dir: str, views: list, fps: float, convention: str = "opencv", refs_from: str | None = None,
              times=None, extra: dict | None = None) -> None
```

Writes views as a clip folder.

| parameter | meaning |
|---|---|
| `clip_dir` | output folder; created when missing |
| `views` | list of `View`; RGB is written as PNG frames, `depth` as float32, `ids` as uint8, `normal` as float16 |
| `fps` | frame rate of the frames, in Hz |
| `convention` | axis convention of the views' `cam_to_world` and `normal`, `"opencv"` or `"opengl"`; stored in `clip.json`, nothing is converted |
| `refs_from` | an existing reference folder (with `refs.json`); copied to `<clip_dir>/refs` |
| `times` | optional per-frame times in seconds, length `T`; stored in `clip.json` as `times` |
| `extra` | additional keys for `clip.json` (your own metadata) |

Raises `ValueError` when instance ids are outside `0..255` (`camera <name>: instance ids must be in 0..255, got ...`)
or `convention` is unknown. It checks nothing else: run `robotdlss check <clip_dir>` afterwards.

## `save_outputs`

```python
def save_outputs(res: dict, out_dir: str, fps: float, video: bool = True, info: dict | None = None) -> None
```

Writes the dictionary returned by `render`: `<out_dir>/<name>.mp4` (H.264; needs PyAV, installed by the extra
`robotdlss[video]`) or, with `video=False` or without PyAV, PNG frames in `<out_dir>/<name>/`. With `info`, also `<out_dir>/render_info.json`.

## `robotdlss.clip.write_video`

```python
def write_video(path: str, frames: np.ndarray, fps: float, crf: int = 16) -> None
```

`(T, H, W, 3)` uint8 to an H.264 mp4 (yuv420p, faststart). Odd sizes are cropped by one pixel.

## `robotdlss.hub`

Where the model files come from. Useful for offline machines.

```python
MODEL_REPO = "allenai/RobotDLSS"
FLUX_REPO = "black-forest-labs/FLUX.2-klein-4B"
MODEL_FILES = ["config.json", "model.safetensors"]
FLUX_FILES = ["model_index.json", "transformer/*", "vae/*", "scheduler/*"]

def resolve_model(model: str = MODEL_REPO, revision: str | None = None) -> tuple   # (config.json path, model.safetensors path)
def resolve_flux(flux: str = FLUX_REPO) -> str                                     # local diffusers folder
def resolve_distilled(model: str = MODEL_REPO, variant: str = "distilled-l", revision: str | None = None) -> str
                                                                                    # local folder of a distilled variant
```

Both accept a local folder or a Hub repository id and download only the listed files.
Offline use: download on a machine with network access, copy the folders, pass them to `from_pretrained`.

```bash
hf download allenai/RobotDLSS config.json model.safetensors --local-dir weights/robotdlss
hf download allenai/RobotDLSS --include "distilled-l/*" --local-dir weights/robotdlss      # a distilled model
hf download black-forest-labs/FLUX.2-klein-4B --include "model_index.json" "transformer/*" "vae/*" "scheduler/*" --local-dir weights/flux2-klein-4b
```

## Not available yet

- **A frame-by-frame session with the full model** (planned). The distilled models have one: `open_stream`
  ([distilled.md](https://allenai.github.io/RobotDLSS/docs/distilled.md#render-frame-by-frame)). With the full model, `render` takes a whole clip; to render
  inside a control loop, call `render` with one-frame views, `temporal=False` and `pad_to=0`; frames are then
  independent and flicker ([tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#not-available-yet)).
- **Off-centre principal point, non-square pixels, lens distortion.** Resample the images first.
- **Camera parameters for references** other than `camera_of`.
- **More than 8 references.** More than 5 cameras per call has not been tested.
- **Training and fine-tuning code.**

## Related pages

- Command line: [cli.md](https://allenai.github.io/RobotDLSS/docs/cli.md)
- Formats: [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md), [references.md](https://allenai.github.io/RobotDLSS/docs/references.md)
- Settings and failure modes: [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md)
