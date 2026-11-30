from __future__ import annotations
import collections
import math
import os
import re
import time
from typing import Callable
import yaml


class YamlLoader(yaml.SafeLoader):
    pass


YamlLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile("^[-+]?(?:[0-9]+\\.?[0-9]*|\\.[0-9]+)[eE][-+]?[0-9]+$"), list("-+0123456789.")
)


def lr_factor(
    step: int,
    warmup: int,
    total: int | None = None,
    floor: float = 0.1,
    schedule: str = "cosine",
    decay_start: int | None = None,
) -> float:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class StagedWriter:
    def __init__(
        self,
        local_dir: str | None,
        log: Callable[[str], None] = print,
        max_pending: int = 1,
        tries: int = 3,
        retry_wait_s: float = 30.0,
    ):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def write(self, dest: str, fill: Callable[[str], None], then: Callable[[], None] | None = None) -> None:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def wait(self) -> None:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
