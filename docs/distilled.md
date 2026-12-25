# Distilled models

After this page you can choose between the full RobotDLSS model and the three distilled models, render a clip with a
distilled model, and render one camera frame by frame inside a control loop.

## What the distilled models are

The full RobotDLSS model renders about 7 to 12 frames per second on an H100. That is fast enough to convert datasets,
but too slow to sit inside a simulation loop that a policy or a person interacts with. The distilled models fill that
gap. Each one is a smaller network that was trained to reproduce the full model's output: the full model rendered the
training clips, and the smaller network learned to match those renders, together with real ground-truth frames where
the training data has them. This training method is called distillation.

The three variants are three sizes of the same design. The letter is the size: `distilled-l` (large) keeps the most
of the full model and comes closest to its frames, `distilled-s` (small) is the fastest, and `distilled-m` (medium)
lies in between. The frame rates measured on each GPU are in the [speed table](#speed) below.

| variant | size | parameters | file | internal resolution | what is smaller than in the full model |
|---|---|---|---|---|---|
| `distilled-l` | large: the closest to the full model | 1.15B | 2.35 GB | 3/4 of the output size | 10 of 24 DINOv3 layers, 8 of 18 backbone blocks, 11 of 25 rendering blocks with 20 instead of 24 attention heads |
| `distilled-m` | medium | 0.84B | 1.72 GB | 3/4 of the output size | 8 DINOv3 layers, 6 backbone blocks, 8 rendering blocks with 20 heads |
| `distilled-s` | small: the fastest | 0.63B | 1.30 GB | 1/2 of the output size | 6 DINOv3 layers, 4 backbone blocks, 7 rendering blocks with 16 heads |

For comparison, the full model has 1.19B trained parameters (4.8 GB) and uses the 4B-parameter FLUX.2 [klein]
transformer, which is downloaded separately. In all three distilled models the MLPs are narrower as well.

What stays the same:

- the inputs: simulated RGB, depth, instance ids, camera poses and 1 to 8 reference photos, in the same formats
  ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md), [references.md](https://allenai.github.io/RobotDLSS/docs/references.md));
- the reference reading: every patch of the simulated frame reads its appearance from the reference photos;
- the anchor: every frame reads the first output frame;
- the long-term memory of earlier output frames per camera ([tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#long-clips));
- any aspect ratio, as with the full model.

What is different:

- The previous output frame. `distilled-l` reads it on every frame, as the full model does. `distilled-m` updates
  this context only on every fourth frame and reuses it in between. `distilled-s` does not read it at all and relies
  on the anchor and the long-term memory; this makes it faster, but it flickers more on some clips.
- The FLUX.2 [klein] VAE is replaced by a small encoder and decoder, and the picture is rendered at the internal
  resolution, then brought to the output size by a small upsampling network that takes the simulated frame as a
  guide for edges. FLUX.2 [klein] does not have to be downloaded.
- One camera at a time. `render` still accepts several cameras, but renders them one after another, without the
  joint attention between cameras of the full model.
- Depth and camera poses are required for every frame. Instance ids are optional but recommended. `View.normal` is
  not used: normals are computed from depth on the GPU.
- `reanchor_every_s` and `pad_to` are not used.

## Quality

The distilled models are less faithful than the full model. They follow the simulated geometry closely and take
colours and materials from the reference photos, but fine textures from the photos (print on boxes, wood grain,
cloth) are softer, and regions that are filled in from the photos alone (pixels without geometry) are less detailed.
The smaller the variant, the larger the gap.

Measured on the comparison set of the paper's main table. Every clip is center-cropped to a square and resized to
512 x 512, video clips are rendered frame by frame, and scores are computed on valid pixels, so the full model's
numbers differ from the paper's. Static: real clips from static cameras; Motion: real clips with moving cameras and
objects; Sim: held-out simulated targets. LPIPS: lower is better; PSNR: higher is better; R_warp: 1 means as stable
as the real video, larger means flicker.

| model | Static LPIPS | Static PSNR | Motion LPIPS | Motion PSNR | Sim LPIPS | Sim PSNR | FID | R_warp, static cameras |
|---|---|---|---|---|---|---|---|---|
| full model | 0.182 | 20.09 dB | 0.369 | 15.94 dB | 0.152 | 25.97 dB | 92.9 | 0.66 |
| `distilled-l` | 0.191 | 19.72 dB | 0.399 | 15.23 dB | 0.195 | 23.42 dB | 97.6 | 0.82 |
| `distilled-m` | 0.197 | 19.52 dB | 0.408 | 15.05 dB | 0.209 | 22.48 dB | 103.1 | 0.99 |
| `distilled-s` | 0.221 | 19.12 dB | 0.440 | 14.87 dB | 0.260 | 20.86 dB | 112.8 | 1.71 |
| simulated frame as is (for reference) | 0.536 | 12.40 dB | 0.547 | 13.46 dB | 0.436 | 11.55 dB | 180.8 | 0.26 |

On real frames `distilled-l` is 0.4 to 0.7 dB below the full model, `distilled-m` 0.6 to 0.9 dB and `distilled-s`
about 1 dB. On simulated targets the gap is larger (2.6, 3.5 and 5.1 dB). The R_warp of `distilled-s` comes mostly
from clips with simulated targets; on the static real cameras it is close to the full model's. The model card lists
all conditions of the comparison, including diverse robots and background in-fill.

A known case: in the DuoBench example clip ([examples.md](https://allenai.github.io/RobotDLSS/docs/examples.md)), two green mats on the table are rendered as
part of the wooden table top by `distilled-l` and `distilled-m`, and faint and partly see-through by `distilled-s`,
while the full model renders them as mats. Check flat objects such as mats or cloths against the full model's output.

Use the full model when quality matters more than speed, for example to convert a dataset for policy training.
Use a distilled model when the renderer has to keep up with a running simulation: closed-loop policy evaluation,
interactive tools, or quick previews of a scene setup.

## Speed

One camera, frame by frame, with depth, poses and instance ids, the long-term memory on, inputs and outputs already
on the GPU, speed `fast`, median over a 265-frame clip after a warm-up pass:

| model | L40S, 512 x 512 | L40S, 448 x 256 | H100, 512 x 512 | H100, 448 x 256 | GPU memory, 512 x 512 |
|---|---|---|---|---|---|
| full model | 311 ms (3.2 FPS) | not measured | 145 ms (6.9 FPS) | 85 ms (11.8 FPS) | about 20 GiB |
| `distilled-l` | 22.9 ms (44 FPS) | 13.8 ms (72 FPS) | 16.1 ms (62 FPS) | 10.5 ms (95 FPS) | about 3 GiB |
| `distilled-m` | 14.4 ms (69 FPS) | 9.0 ms (111 FPS) | 11.2 ms (89 FPS) | 7.4 ms (135 FPS) | about 2.5 GiB |
| `distilled-s` | 7.6 ms (131 FPS) | 6.0 ms (166 FPS) | 6.2 ms (160 FPS) | 5.2 ms (192 FPS) | about 2 GiB |

<!-- Measured 2026-12-23 and 2026-12-24 in a fresh install of this package (TensorRT 10.16, FP8 on), DuoBench head
     camera, median of frames 40-265 of a second pass. -->

On the H100, FP8 saves only 2 to 4 percent: without it, the three models take 16.8, 11.4 and 6.4 ms at 512 x 512.

The first frame of a clip takes longer (it renders the anchor), and the first clip of a new picture size warms up;
see below. Copying frames between the CPU and the GPU is extra: pass GPU tensors to `Stream.step` when your
simulator renders on the GPU.

### Speed settings

The `speed` argument of `from_pretrained` (and `--speed` of the command line) means the following for the distilled
models:

| `speed` | what it does | warm-up of the first clip of a new size |
|---|---|---|
| `"fast"` | the whole frame compiled with `torch.compile` and replayed as one CUDA graph; FP8 matrix multiplications on GPUs that support them (compute capability 8.9 or newer: L40S, RTX 40 series, H100, B200); TensorRT for the small convolutional networks when the `tensorrt` extra is installed | 2 to 5 minutes, plus 2 to 4 minutes once per GPU model and size for the TensorRT engines (cached in `~/.cache/robotdlss`) |
| `"balanced"` | the frame replayed as one CUDA graph, bfloat16 | a few seconds |
| `"exact"` | eager PyTorch, bfloat16 | none |
| `"reference"` | eager PyTorch, float32; also runs on the CPU (slowly), for tests | none |

Install the optional TensorRT support (TensorRT 10; 10.13 tested) with:

```bash
uv pip install -e ".[video,tensorrt]"
```

Without it, or when an engine cannot be built, `"fast"` runs these networks in PyTorch and prints a note.

## Render a clip

Command line:

```bash
robotdlss render examples/lab_clip --out out/lab_clip_distilled --variant distilled-l --speed balanced
```

Python:

```python
from robotdlss import RobotDLSS, load_clip

model = RobotDLSS.from_pretrained(variant="distilled-l", speed="fast")
res, info = model.render_clip("examples/lab_clip", "out/lab_clip_distilled")
```

The output size follows `short_side` as with the full model ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#output-size)). The first use
downloads only the variant's folder of the model repository (`distilled-l/config.json` and
`distilled-l/model.safetensors`, 2.35 GB; `distilled-m` 1.72 GB, `distilled-s` 1.30 GB).

## Render frame by frame

`open_stream` starts a session for one camera; `step` renders one frame and returns it at once. The first call of
`step` prepares the references against that frame, so pass the clip's first frame first.

```python
from robotdlss import RobotDLSS

model = RobotDLSS.from_pretrained(variant="distilled-l", speed="fast")
stream = model.open_stream(references="my_scene/refs", focal=fx, name="front", convention="opencv",
                           short_side=256)
for t in range(steps):
    rgb, depth, ids, c2w = sim.render("front")           # (H, W, 3) uint8, (H, W) m, (H, W) uint8, (4, 4)
    frame = stream.step(rgb, depth, ids, c2w, time=t / fps)   # (h, w, 3) uint8
    action = policy(frame)
    sim.step(action)
```

- NumPy inputs of any size are centre-cropped to the output aspect ratio and resized on the CPU.
- Torch tensors on the GPU are used as they are and must already have the output size, `stream.size`, or
  `robotdlss.render_size(H, W, short_side)` before the first frame. With `output="torch"` the frame stays on the
  GPU as well. This is the fastest path.
- `time` is the frame's time in seconds. The memory stores a frame about every second, or when the camera has moved
  or turned noticeably, so pass the actual capture times.
- One stream per loaded model at a time: `open_stream` ends the previous stream. To render several cameras, load the
  model once per camera.

## Choosing a variant

1. Start with `distilled-l`: it is the closest to the full model and the most stable from frame to frame.
2. If your loop needs more frames per second, try `distilled-m`, then `distilled-s`, and compare the frames. Watch
   for flicker with `distilled-s`.
3. Lower `short_side` before you pick a smaller variant: 448 x 256 is 1.2 to 1.7 times faster than 512 x 512.

## Licence

The distilled weights were trained from the full model and contain parts derived from DINOv3 ViT-L/16 (fine-tuned
backbone layers) and from FLUX.2 [klein] 4B (rendering blocks and decoder initialised from its weights). The DINOv3
License applies to the DINOv3-derived parts, as for the full model; the FLUX.2 [klein] 4B parts come from
weights released under Apache-2.0. See `NOTICE` and the model card.
