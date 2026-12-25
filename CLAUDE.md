# RobotDLSS: notes for coding agents

RobotDLSS renders simulated robot videos into photorealistic, pixel-aligned frames, using 1 to 8 reference photos of
the target scene. This repository holds the inference package `robotdlss`, its docs and examples.

- Start with the docs index [docs/llms.txt](docs/llms.txt). Every page is plain Markdown and usable on its own.
- First render of the user's simulated data: [docs/quickstart.md](docs/quickstart.md), then
  [docs/inputs.md](docs/inputs.md) and [docs/references.md](docs/references.md).
- A new real workspace from a few phone and robot-camera photos, with optional masks and camera calibration:
  [docs/new-scene.md](docs/new-scene.md).
- Ready-made example scenes to copy (bimanual FR3 Duo with two moving wrist cameras, Unitree G1 humanoid, ALOHA with
  a deformable rope), each with its references, labels and the reason for every choice:
  [docs/examples.md](docs/examples.md). Start from the one closest to the user's robot.
- A whole MuJoCo dataset: [docs/rerender.md](docs/rerender.md).
- Frame by frame inside a running simulation or control loop: the distilled models, `open_stream` and `Stream.step`
  ([docs/distilled.md](docs/distilled.md)). They are faster and less detailed than the full model and render one
  camera at a time. Start with `distilled-l` (the closest to the full model); `distilled-s` is the fastest but
  flickers more on some clips.
- The condensed workflow is the Claude Code skill [skills/robotdlss/SKILL.md](skills/robotdlss/SKILL.md). To use it in
  another project, copy the folder to `.claude/skills/robotdlss/` there.
- Do not invent functions or flags: the whole API is in [docs/python-api.md](docs/python-api.md) and
  [docs/cli.md](docs/cli.md).
- GPU work needs one NVIDIA GPU with 17 GiB or more free (the distilled models: about 3 GiB). `robotdlss check` and
  all export and labelling work need no GPU.
