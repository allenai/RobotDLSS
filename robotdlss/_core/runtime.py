"""Runtime helpers of the fast path."""

from __future__ import annotations

import os


def pin_ptxas(log=print):
    """Blackwell GPUs with an NVIDIA driver older than r580: point Triton (used by ``torch.compile``) at its bundled
    CUDA 12 ``ptxas``.  Its default Blackwell assembler targets CUDA 13, whose binaries those drivers cannot load
    ("device kernel image is invalid").  No effect on other GPUs or when the variable is already set."""
    import re
    import subprocess

    import torch

    key = "TRITON_PTXAS_BLACKWELL_PATH"
    if os.environ.get(key) or not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 10:
        return None
    try:
        drv = (
            subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=30)
            .decode()
            .strip()
            .splitlines()[0]
        )
        if int(drv.split(".")[0]) >= 580:
            return None
        import triton

        path = os.path.join(os.path.dirname(os.path.abspath(triton.__file__)), "backends", "nvidia", "bin", "ptxas")
        ver = re.search(r"release (\d+)\.(\d+)", subprocess.check_output([path, "--version"], timeout=30).decode())
        if ver is None or int(ver.group(1)) > 12:
            return None
    except Exception:  # noqa: BLE001
        return None
    os.environ[key] = path
    log(f"[robotdlss] Triton ptxas pinned to {path} (driver {drv})")
    return path
