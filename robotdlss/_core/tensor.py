from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def offsets_of(lengths) -> Int[Tensor, "G+1"]:
    return F.pad(torch.as_tensor(lengths, dtype=torch.long).cumsum(0), (1, 0)).int()


def to_uint8(picture: Float[Tensor, "3 H W"]) -> UInt8[np.ndarray, "H W 3"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def stack_strips(strips: list) -> UInt8[np.ndarray, "H W 3"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def ssim_map(
    x: Float[Tensor, "N 3 H W"], y: Float[Tensor, "N 3 H W"], c1=0.01**2, c2=0.03**2
) -> Float[Tensor, "N 3 H W"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def warp_frame0_to_1(
    img0: Float[Tensor, "N C H W"],
    depth1: Float[Tensor, "N 1 H W"],
    is_valid1: Bool[Tensor, "N 1 H W"],
    intrinsics: Float[Tensor, "N 2 3 3"],
    c2w: Float[Tensor, "N 2 4 4"],
) -> tuple[Float[Tensor, "N C H W"], Bool[Tensor, "N 1 H W"], Float[Tensor, "N 1 H W"]]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
