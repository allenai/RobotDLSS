"""Measured cameras of reference photos: the refs.json keys ``K`` and ``c2w`` (numpy only, no torch)."""
from __future__ import annotations

import numpy as np


def parse(r: dict, convention: str = "opengl") -> tuple[np.ndarray, np.ndarray] | None:
    """(K, c2w) of one refs.json entry, or None when it has neither key.

    ``K``: 3 x 3 intrinsics in pixels of the photo file as OpenCV reads it (upright), ``[[fx, s, cx], [0, fy, cy],
    [0, 0, 1]]``.  ``c2w``: 4 x 4 camera-to-world matrix in metres, in the world frame of the clip's ``cam_to_world``
    and in the clip's axis convention.  The returned c2w is in OpenGL axes (+x right, +y up, looking along -z), the
    convention used inside the package; its rotation is re-orthonormalised.  Raises ValueError with a message for the
    user."""
    has_k, has_pose = r.get("K") is not None, r.get("c2w") is not None
    if not (has_k or has_pose):
        return None
    name = r.get("file", "?")
    if has_k != has_pose:
        raise ValueError(f"reference {name}: give both 'K' and 'c2w' (a measured camera needs intrinsics and a pose)")
    try:
        K = np.asarray(r["K"], np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        raise ValueError(f"reference {name}: 'K' must be a 3 x 3 matrix (9 numbers)") from None
    try:
        c2w = np.asarray(r["c2w"], np.float64).reshape(4, 4)
    except (TypeError, ValueError):
        raise ValueError(f"reference {name}: 'c2w' must be a 4 x 4 matrix (16 numbers)") from None
    if not (np.isfinite(K).all() and np.isfinite(c2w).all()):
        raise ValueError(f"reference {name}: 'K' and 'c2w' must be finite numbers")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or abs(K[1, 0]) > 1e-9 or np.abs(K[2] - [0.0, 0.0, 1.0]).max() > 1e-6:
        raise ValueError(f"reference {name}: 'K' must be [[fx, s, cx], [0, fy, cy], [0, 0, 1]] with fx, fy > 0")
    if np.abs(c2w[3] - [0.0, 0.0, 0.0, 1.0]).max() > 1e-6:
        raise ValueError(f"reference {name}: the last row of 'c2w' must be [0, 0, 0, 1]")
    rot = c2w[:3, :3]
    if np.abs(rot.T @ rot - np.eye(3)).max() > 1e-2 or np.linalg.det(rot) <= 0:
        raise ValueError(f"reference {name}: the upper-left 3 x 3 block of 'c2w' must be a rotation (orthonormal, "
                         f"determinant +1); a scaled or mirrored matrix is not a camera pose")
    u, _, vt = np.linalg.svd(rot)
    c2w = c2w.copy()
    c2w[:3, :3] = u @ vt
    if convention == "opencv":  # +x right, +y down, +z forward  ->  +x right, +y up, looking along -z
        c2w[:3, 1] *= -1
        c2w[:3, 2] *= -1
    elif convention != "opengl":
        raise ValueError(f"convention {convention!r}: 'opencv' or 'opengl'")
    return K, c2w
