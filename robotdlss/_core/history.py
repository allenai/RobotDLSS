from __future__ import annotations
import contextlib
import dataclasses
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import content_gate as CG


@dataclasses.dataclass
class HistoryConfig:
    enabled: bool = False
    k_max: int = 8
    k_eval: int = 8
    full_frames: int = 0
    low_scale: float = 0.5
    ids: bool = False
    camera_drop: float = 0.2
    read_blocks: str = "all"
    merge_anchor: bool = True
    lora_rank: int = 16
    content_gate: bool = False
    temporal_read: bool = False
    temporal_window: int = 3
    gaps_s: tuple = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
    degrade: bool = True
    blur_p: float = 0.5
    blur_sigma: tuple = (0.3, 1.2)
    gain: float = 0.04
    offset: float = 2.0 / 255
    noise: float = 2.0 / 255
    freqs: int = 8


def fourier(x, n: int, lo: float = 1 / 30, hi: float = 30.0):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


TIMER = {"on": os.environ.get("V16B_TIMING", "0") == "1", "stack": [], "sums": {}}


@contextlib.contextmanager
def timed(name: str):
    if not TIMER["on"]:
        yield
        return
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def add(name: str, seconds: float):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


_SUBCLASSES = {}


def install(model, cfg: HistoryConfig) -> int:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
