<p>
  <a href="https://allenai.org"><img align="right" src="docs/assets/ai2_logo_header.svg" alt="Ai2 (Allen Institute for AI)" height="112"></a>
  <img src="docs/assets/robotdlss_logo_light.svg#gh-light-mode-only" alt="RobotDLSS" height="112">
  <img src="docs/assets/robotdlss_logo_dark.svg#gh-dark-mode-only" alt="RobotDLSS" height="112">
</p>

# Sim-to-Real Rendering from Reference Images

RobotDLSS turns a simulated robot video into photorealistic frames that are pixel-aligned with the simulation.
Inputs: the simulator's RGB (plus optional depth, instance ids and camera poses) and 1 to 8 reference photos of the
target scene, robot and objects.
One forward step per frame: about 12 FPS for streamed video of one camera at 448 x 256 on one H100, with a long-term
memory that keeps long videos consistent.
Three smaller distilled models stream one camera frame by frame at 44 to 131 frames per second (512 x 512, one L40S),
for closed-loop use, with lower fidelity than the full model.
Uses: turning simulated demonstrations into realistic training data for robot policies, and evaluating real-robot
policies in simulation.
This repository holds the inference code and a workflow that re-renders whole MuJoCo datasets. The weights and a
re-rendered dataset are on the Hugging Face Hub.

![Simulated input, reference photos and the RobotDLSS output](docs/assets/teaser.jpg)

[Paper](https://arxiv.org/abs/2612.14021) | [Website](https://allenai.github.io/RobotDLSS) |
[Docs](docs/quickstart.md) |
[Model](https://huggingface.co/allenai/RobotDLSS) |
[Dataset](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces)

Xinyu Zhang<sup>1</sup>, Tobias Jülg<sup>2</sup>, Naman Shah<sup>1</sup>, Max Argus<sup>1</sup>, Jason Lee<sup>3</sup>,
Winson Han<sup>1</sup>, Sumeet Batra<sup>1</sup>, Rohun Tripathi<sup>1</sup>, Jiafei Duan<sup>4</sup>,
Dieter Fox<sup>1</sup>

<sup>1</sup>Allen Institute for AI, <sup>2</sup>University of Technology Nuremberg, <sup>3</sup>Stanford University,
<sup>4</sup>National University of Singapore

## Use it with your coding agent

Clone this repository, open it in your coding agent (Claude Code or similar) and paste:

```text
Read docs/quickstart.md in this repository and follow the instructions to render my first simulated clip with RobotDLSS.
```

For a new real workspace, take a few photos with a phone and the robot's cameras, and paste:

```text
Read docs/new-scene.md. The photos of my new workspace are in <folder>. Set up the references for my simulated clip
<clip folder> and render it with RobotDLSS.
```

The docs are plain Markdown, one task per page, with an index in [docs/llms.txt](docs/llms.txt).
A Claude Code skill is in [skills/robotdlss/SKILL.md](skills/robotdlss/SKILL.md); copy the folder to
`.claude/skills/robotdlss/` in your own project to make it available there.

## Install

With `uv`, from a clone (recommended: the docs and examples are then on disk for you and your agent):

```bash
git clone https://github.com/allenai/RobotDLSS.git
cd RobotDLSS
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
uv pip install -e ".[video]"
```

With `pip`:

```bash
git clone https://github.com/allenai/RobotDLSS.git
cd RobotDLSS
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
pip install -e ".[video]"
```

Without a clone, into an existing environment:

```bash
uv pip install "robotdlss[video] @ git+https://github.com/allenai/RobotDLSS"
```

The extra `video` installs PyAV for mp4 output; without it results are written as PNG frames. The torch line installs
the tested build (2.13, CUDA 12.9); skip it to keep a torch you already have (2.6 or newer).

Check the installation:

```bash
python -m robotdlss info
```

The first render downloads the RobotDLSS weights (about 4.8 GB) and the transformer and VAE of FLUX.2 [klein] 4B
(about 8 GB). The FLUX.2 text encoder is not needed and is not downloaded.

## Render

The example clip is stored in the model repository. Download and unpack it (3 cameras `front`, `side`, `gripper`;
32 frames at 25 fps; 896 x 512; 8 references):

```bash
hf download allenai/RobotDLSS examples/lab_clip.tar --local-dir .
tar xf examples/lab_clip.tar -C examples/
```

Command line (`robotdlss ...` and `python -m robotdlss ...` are the same program):

```bash
robotdlss render examples/lab_clip --out out/lab_clip --speed balanced
```

Python:

```python
from robotdlss import RobotDLSS, View

model = RobotDLSS.from_pretrained(speed="balanced")   # "fast" for batch rendering
out = model.render(
    views=[View(rgb=rgb, depth=depth, ids=ids, focal=fx, cam_to_world=c2w, static=True, name="front")],
    references="my_clip/refs",                        # a folder with refs.json and the photos
    fps=15,
    convention="opencv",                              # or "opengl" (MuJoCo cam_xmat)
)
frames = out["front"]                                 # (T, 256, w, 3) uint8
```

`rgb` is `(T, H, W, 3)` uint8, `depth` is `(T, H, W)` planar depth in metres, `ids` is `(T, H, W)` uint8 instance
ids. The exact formats are in [docs/inputs.md](docs/inputs.md); the reference photos are described in
[docs/references.md](docs/references.md).

## Long videos

Each camera keeps a long-term memory of its own earlier output frames while a clip streams (one stored about every
second or after a large camera move, up to 32), and every frame reads it. Static regions and places the camera comes
back to keep their look over long videos. Render a long episode in one `render` call: the memory lives for one call.
See [docs/tips.md](docs/tips.md#long-clips).

## Distilled models

Three smaller models were distilled from the full model, in three sizes: `distilled-l` (large), `distilled-m`
(medium) and `distilled-s` (small). They take the same inputs and keep the reference reading and the long-term
memory, but render one camera at a time and need depth and camera poses for every frame. They are fast enough to run
inside a simulation loop; their frames are less detailed than the full model's, and the smaller the model, the larger
the gap.

| model | L40S, 512 x 512 | H100, 512 x 512 | static cameras, PSNR / LPIPS | held-out simulation, PSNR / LPIPS |
|---|---|---|---|---|
| full model | 3.2 FPS | 6.9 FPS | 20.1 dB / 0.182 | 26.0 dB / 0.152 |
| `distilled-l` | 44 FPS | 62 FPS | 19.7 dB / 0.191 | 23.4 dB / 0.195 |
| `distilled-m` | 69 FPS | 89 FPS | 19.5 dB / 0.197 | 22.5 dB / 0.209 |
| `distilled-s` | 131 FPS | 160 FPS | 19.1 dB / 0.221 | 20.9 dB / 0.260 |

Speed: one camera, frame by frame, inputs and outputs on the GPU, speed `fast`, long-term memory on. Quality: the
comparison set of the paper's main table, center-cropped to 512 x 512; higher PSNR and lower LPIPS are better.
Start with `distilled-l`; `distilled-s` is the fastest but flickers more on some clips.

```bash
robotdlss render examples/lab_clip --out out/lab_clip_distilled --variant distilled-l
```

```python
model = RobotDLSS.from_pretrained(variant="distilled-l")
stream = model.open_stream(references="my_scene/refs", focal=fx, convention="opencv")
frame = stream.step(rgb, depth, ids, cam_to_world)       # one frame in, one frame out
```

See [docs/distilled.md](docs/distilled.md) for the quality comparison, speed settings and the frame-by-frame API.

## Re-render a dataset

`rerender/` re-renders a whole MuJoCo dataset in the MolmoSpaces layout: it replays the recorded states for depth
and instance ids, generates reference pictures per episode with FLUX.2 [klein], renders all cameras of each episode
together and writes videos with the original names plus a new split. One worker per GPU, resumable, also across
machines. See [docs/rerender.md](docs/rerender.md).

## Documentation

| page | what it covers |
|---|---|
| [docs/quickstart.md](docs/quickstart.md) | first render, with a coding agent or by hand |
| [docs/inputs.md](docs/inputs.md) | the clip folder, the `View` fields, export recipes for MuJoCo, Isaac Lab, ManiSkill |
| [docs/references.md](docs/references.md) | taking, labelling and listing reference photos (`refs.json`) |
| [docs/new-scene.md](docs/new-scene.md) | a new real workspace from a few phone and robot-camera photos; optional masks and camera calibration |
| [docs/examples.md](docs/examples.md) | example scenes to download and copy: bimanual FR3 Duo with wrist cameras, Unitree G1 humanoid, ALOHA rope |
| [docs/tips.md](docs/tips.md) | failure modes ordered by impact, throughput rules, long clips and the long-term memory, limits of the model |
| [docs/distilled.md](docs/distilled.md) | the distilled models: quality, speed, frame-by-frame rendering inside a control loop |
| [docs/python-api.md](docs/python-api.md) | every public function and parameter |
| [docs/cli.md](docs/cli.md) | `robotdlss render`, `check`, `info` |
| [docs/rerender.md](docs/rerender.md) | re-rendering a whole MuJoCo dataset (MolmoSpaces layout) on one or many GPUs |
| [docs/data.md](docs/data.md) | the re-rendered MolmoSpaces dataset |
| [docs/troubleshooting.md](docs/troubleshooting.md) | install, GPU, compile, memory and Hub problems |
| [examples/README.md](examples/README.md) | runnable scripts, including a MuJoCo exporter |

## Requirements

| item | requirement |
|---|---|
| GPU | one NVIDIA GPU; about 17 GiB of GPU memory for one camera at 448 x 256; a 24 GB card or larger recommended. The distilled models need 2 to 3 GiB |
| GPUs tested | H100 with this package; B200 and A100 with the same model code before it was packaged. The distilled models: L40S and H100 |
| OS | Linux |
| Python | 3.10 or newer; 3.12 tested |
| PyTorch | 2.13.0, CUDA 12.9 build (`cu129`) tested |
| Other libraries | tested with diffusers 0.39.0, transformers 4.57.6, peft 0.21.0; transformers below 5 is required for now |
| Disk | about 13 GB for the model files (Hugging Face cache) |
| Blackwell GPUs (for example B200) with NVIDIA driver older than 580 | supported; the package pins Triton's `ptxas` automatically; set `TORCH_DISABLE_NATIVE_JIT=1` |

There is no CPU mode for practical use. `robotdlss check` and `robotdlss info` run without a GPU.

## Speed

Measured on one H100 through `render()` on a 128-frame clip with 8 reference photos, after warm-up. The numbers are
the GPU part of one call: the model plus the copies to and from the GPU.

| speed setting | one camera at 448 x 256, streamed video (`temporal=True`, the default) | one camera, independent frames (`temporal=False`) | three cameras rendered jointly at short side 256 |
|---|---|---|---|
| `fast` (CUDA graphs + `torch.compile`) | 11.8 FPS | 14.9 FPS | 56 ms per camera-frame |
| `balanced` (CUDA graphs only) | 8.4 FPS | 10.8 FPS | 82 ms per camera-frame |
| `exact` (eager PyTorch with caches) | 4.9 FPS | 6.2 FPS | 100 ms per camera-frame |
| `reference` (plain PyTorch) | 3.5 FPS | 4.4 FPS | 131 ms per camera-frame |

Streamed video includes the long-term memory; `memory=False` is about 5 to 10 % faster. Independent frames do not use
the memory.
Peak GPU memory for a 128-frame clip with `fast`: 16.2 GiB for one camera, 25.0 GiB for three cameras. GPU memory
stays about the same for long clips: a 2048-frame clip (82 seconds) rendered at 11 FPS.

Input preparation on the CPU (image resize, surface normals from depth) is extra: about 26 ms per camera-frame for
896 x 512 inputs on a 128-frame clip, and about 10 minutes for the 2048-frame clip. Pass the simulator's normals to
skip the most expensive part.
The first clip of each new layout warms up: 1 to 3 minutes with `fast` (about 3 minutes for the 3-camera example
clip in a new environment) and 10 to 40 seconds with `balanced`.
See [docs/tips.md](docs/tips.md#batch-rendering-with-speedfast) before a large batch job.

## What is released

- Inference code: this repository.
- Weights: [`allenai/RobotDLSS`](https://huggingface.co/allenai/RobotDLSS): the full model at the top level, the
  distilled models in the subfolders `distilled-l/`, `distilled-m/` and `distilled-s/`.
- Data: [`allenai/RobotDLSS-MolmoSpaces`](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces), pick-and-place
  demonstrations re-rendered with RobotDLSS ([docs/data.md](docs/data.md)).

Training code is not released.

## Repository layout

| path | content |
|---|---|
| `robotdlss/` | the public API: `api.py` (`RobotDLSS`, `View`), `clip.py` (clip folders), `cli.py` (command line), `hub.py` (model files) |
| `robotdlss/_core/` | the network and the fast path. Extracted automatically from our research code and reduced to the paths that inference uses; code paths outside the tested inference modes raise `NotImplementedError`. `_core/distilled/` holds the distilled models and their streaming runtime |
| `rerender/` | the dataset re-render workflow (`python -m rerender`); not part of the installed package |
| `docs/` | the documentation, plain Markdown, with `llms.txt` |
| `examples/` | example scripts; the example clip is unpacked here |
| `skills/` | a Claude Code skill |
| `CLAUDE.md` | where a coding agent starts in this repository |
| `tests/` | tests |

Use the public API only. Names inside `robotdlss/_core/` may change without notice.

## Citation

```bibtex
@misc{zhang2026robotdlss,
  title         = {RobotDLSS: Sim-to-Real Rendering from Reference Images},
  author        = {Zhang, Xinyu and J{\"u}lg, Tobias and Shah, Naman and Argus, Max and Lee, Jason and Han, Winson and
                   Batra, Sumeet and Tripathi, Rohun and Duan, Jiafei and Fox, Dieter},
  year          = {2026},
  eprint        = {2612.14021},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.14021}
}
```

## Licence and notices

Research use; see `LICENSE` and `NOTICE`. The licence texts are not final.

- The dependencies are not part of this repository; you install them as requirements.
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists them with their licences and notices.
- The weights include a fine-tuned DINOv3 ViT-L backbone. The DINOv3 License applies to that part.
- FLUX.2 [klein] 4B is downloaded from its own repository
  ([`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)) and is licensed
  under Apache-2.0.
- The distilled weights were trained from the full model. They contain parts derived from DINOv3 (the DINOv3 License
  applies to them) and parts derived from FLUX.2 [klein] 4B (rendering blocks and decoder, Apache-2.0); FLUX.2
  [klein] itself is not downloaded for them.
- The dataset has its own licence; see its dataset card.

DLSS is a trademark of NVIDIA Corporation. This project is not affiliated with or endorsed by NVIDIA.
