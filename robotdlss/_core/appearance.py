from __future__ import annotations
import dataclasses
import math
from typing import TYPE_CHECKING
import numpy as np
import torch
import torch.nn.functional as F
from . import batching as R
from . import aug as aug

if TYPE_CHECKING:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
ANCHOR_KINDS = tuple((R.REF_KIND[k] for k in ("overview", "frame")))
CLOSEUP_KINDS = tuple((R.REF_KIND[k] for k in ("crop", "isolated", "cut")))
LUMA = (0.299, 0.587, 0.114)


def planck_gain(n: int, device) -> Float[Tensor, "n 3"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _log_uniform(low: float, high: float) -> float:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
