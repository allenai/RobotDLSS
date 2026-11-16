from __future__ import annotations
import dataclasses
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

PATCH = 16
IID_BACKGROUND, IID_ROBOT, IID_FIRST_OBJECT, IID_INVALID = (0, 1, 10, 255)


def attention(attn: nn.Module, x, adapter=None, rope=None, mask=None):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def mlp(m: nn.Module, x, adapter=None):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class Backbone(nn.Module):
    kind = ""
    n_special = 0


def resize(x, size, mode="bilinear"):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


IID_INFILL = 2
