from __future__ import annotations
import os
import torch
import torch.nn.functional as F

COLLECT = {"on": False}
FLUX_OFF = {"on": os.environ.get("V16C_FLUX_CGATE_OFF", "0") == "1"}


def read(path: str) -> dict | None:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def reset() -> None:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
