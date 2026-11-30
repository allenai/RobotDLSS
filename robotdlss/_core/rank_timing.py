from __future__ import annotations
import os
import time
import torch

FIELDS = (
    "rank",
    "step",
    "unix",
    "forward",
    "backward_compute",
    "backward_total",
    "wait",
    "tokens",
    "rows",
    "anchor",
    "hist_pictures",
    "recompute",
    "mem_gib",
)


def install(model, optimizer, out_dir: str | None) -> None:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def gather(row: list) -> list:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def stats() -> dict:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
