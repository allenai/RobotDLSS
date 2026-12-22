"""RobotDLSS Distilled: smaller networks distilled from the full RobotDLSS model, for streaming one camera frame by frame.

    from robotdlss._core.distilled import load
    net = load("weights/distilled-30", device="cuda")          # config.json + model.safetensors
    stream = net.stream(speed="fast")                           # runtime.DistilledStream
    stream.reset(view, "my_clip/refs", convention="opencv")    # once per clip (frame 0 of the view)
    frame = stream.step(rgb, depth, ids, cam_to_world)          # once per frame, GPU tensors in and out

The public entry points are ``robotdlss.RobotDLSS.from_pretrained(variant=...)``, its ``render`` and ``open_stream``.
"""
from .config import VARIANTS, DistilledConfig, is_distilled
from .model import DistilledNet, load

__all__ = ["VARIANTS", "DistilledConfig", "DistilledNet", "is_distilled", "load"]
