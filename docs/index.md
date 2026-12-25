# Documentation

> How to render your own simulation data with RobotDLSS: setup, inputs, reference photos, the Python API and the command line, and the released dataset.

RobotDLSS turns a simulated robot video into photorealistic frames that stay pixel-aligned with the simulator. It needs two things from you: the simulated clip, and a few reference photos that show what the scene and the objects should look like. These pages explain how to prepare both and how to run the renderer.

The pages are the documentation of the code repository, shown here as they are written there. One page covers one task, and each page can be read on its own.

## Start here

If you work with a coding agent, give it this prompt and let it do the setup with you:

<!-- agent-prompt -->
```text
Read https://allenai.github.io/RobotDLSS/docs/quickstart.md and follow the instructions to render my first simulated clip with RobotDLSS.
```

If you prefer to do it yourself, the [Quickstart](https://allenai.github.io/RobotDLSS/docs/quickstart.md) has the same steps written for a person.

## Pages

| Page | What it covers |
|---|---|
| [Quickstart](https://allenai.github.io/RobotDLSS/docs/quickstart.md) | First render, with a coding agent or by hand |
| [Inputs: the clip folder and the View fields](https://allenai.github.io/RobotDLSS/docs/inputs.md) | The clip folder, the View fields, export recipes for simulators |
| [Reference photos](https://allenai.github.io/RobotDLSS/docs/references.md) | Taking, labelling and listing reference photos |
| [A new real scene](https://allenai.github.io/RobotDLSS/docs/new-scene.md) | A new real workspace: phone and robot-camera photos, masks, calibration |
| [Example scenes](https://allenai.github.io/RobotDLSS/docs/examples.md) | Example scenes to copy: bimanual with wrist cameras, humanoid, deformable rope |
| [Tips and failure modes](https://allenai.github.io/RobotDLSS/docs/tips.md) | Failure modes by impact, resolution, batch rendering |
| [Distilled models](https://allenai.github.io/RobotDLSS/docs/distilled.md) | Smaller distilled models: frame by frame inside a simulation or control loop |
| [Python API](https://allenai.github.io/RobotDLSS/docs/python-api.md) | Every public function and parameter |
| [Command line](https://allenai.github.io/RobotDLSS/docs/cli.md) | robotdlss render, check and info |
| [The RobotDLSS-MolmoSpaces dataset](https://allenai.github.io/RobotDLSS/docs/data.md) | The re-rendered MolmoSpaces dataset |
| [Re-render a MuJoCo dataset](https://allenai.github.io/RobotDLSS/docs/rerender.md) | Re-render a whole MuJoCo dataset in the MolmoSpaces layout |
| [Troubleshooting](https://allenai.github.io/RobotDLSS/docs/troubleshooting.md) | Install, GPU, memory and Hub problems |

## For agents

Every page here is also served as plain Markdown: add `.md` to the page address (`docs/quickstart/` becomes `docs/quickstart.md`). The file `llms.txt` at the site root lists all pages with a one-line description, and `llms-full.txt` holds all of them in one file.

## Resources

- Code: <https://github.com/allenai/RobotDLSS>
- Model weights: <https://huggingface.co/allenai/RobotDLSS>
- Dataset: <https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces>
