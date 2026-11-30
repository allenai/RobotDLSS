"""Dataset re-render: turn a MuJoCo dataset in the MolmoSpaces layout into photorealistic videos with RobotDLSS.

    python -m rerender check --split <split>                      # is the replay aligned with the recorded videos?
    python -m rerender run   --split <split> --out <out> --copies 0,1 --gpus all
    python -m rerender split --out <out> --split <split> --out-base <dir> --copies 0,1
    python -m rerender compare --out <out> --page <dir> --copies 0,1

Documentation: docs/rerender.md.
"""

__version__ = "0.1.0"
