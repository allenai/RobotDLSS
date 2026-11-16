from __future__ import annotations
import dataclasses
import math
from typing import TYPE_CHECKING
import numpy as np
import torch
import torch.nn.functional as F
from . import batching as R
from .appearance import ANCHOR_KINDS, CLOSEUP_KINDS, LUMA, planck_gain
from .tensor import ssim_map

if TYPE_CHECKING:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _log_uniform(n: int, lo: float, hi: float, device) -> Float[Tensor, "n"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
