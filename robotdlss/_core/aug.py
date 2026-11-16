from __future__ import annotations
import dataclasses
import itertools
import math
from typing import TYPE_CHECKING
import cv2
import numpy as np

if TYPE_CHECKING:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
BACKGROUND, UNKNOWN = (0, 255)


def f32(img: UInt8[np.ndarray, "*s"]) -> Float[np.ndarray, "*s"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def u8(x: Float[np.ndarray, "*s"]) -> UInt8[np.ndarray, "*s"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _u(rng, lo, hi) -> float:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _log_uniform(rng, lo, hi) -> float:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _color_sample(rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _color(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _gray(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _contrast(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


_PERMS = [q for q in itertools.permutations(range(3)) if q != (0, 1, 2)]


def _hue_saturation(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _rgb_shift(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _planckian_sample(rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _sepia(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _solarize(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _posterize(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _equalize_bind(img, p):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _equalize(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _clahe(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _exposure_bind(img, p):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _exposure(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _clip_high_bind(img, p):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _clip_high(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _plasma_shadow(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _fog(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _snow(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _spatter(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _spatter_sample(rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _blur_sample(rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _blur(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _ringing(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _flatten(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _noise(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _iso_bind(img, p):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _iso_noise(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _salt_pepper(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _kspace_spike(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _kspace_sample(rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _down_up(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _jpeg(img, p, rng):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


@dataclasses.dataclass(frozen=True)
class Op:
    kind: str
    sample: object
    apply: object
    bind: object = None
    note: str = ""


OPS = {
    "color": Op(
        "colour",
        _color_sample,
        _color,
        lambda img, p: dict(mu=float(f32(img).mean()) * p["gain"]),
        "exposure x0.70-1.42, white balance x0.89-1.13 (R, B), contrast, saturation, gamma",
    ),
    "gray": Op("colour", lambda rng: dict(alpha=_u(rng, 0.5, 1.0)), _gray, note="to grey, mixed 50-100 %"),
    "contrast": Op(
        "colour",
        lambda rng: dict(brightness=_u(rng, -0.2, 0.2), contrast=_log_uniform(rng, 0.6, 1.6)),
        _contrast,
        note="brightness +-0.2, contrast x0.6-1.6",
    ),
    "channel_shuffle": Op(
        "colour",
        lambda rng: dict(perm=list(_PERMS[int(rng.integers(len(_PERMS)))])),
        lambda img, p, rng: np.ascontiguousarray(img[..., p["perm"]]),
        note="R, G, B reordered",
    ),
    "hue_saturation": Op(
        "colour",
        lambda rng: dict(
            hue=int(rng.integers(-15, 16)), sat=_log_uniform(rng, 0.5, 1.6), val=int(rng.integers(-25, 26))
        ),
        _hue_saturation,
        note="hue +-30 deg, saturation x0.5-1.6, value +-25",
    ),
    "rgb_shift": Op(
        "colour",
        lambda rng: dict(shift=[int(s) for s in rng.integers(-25, 26, 3)]),
        _rgb_shift,
        note="each channel +-25",
    ),
    "planckian": Op(
        "colour",
        _planckian_sample,
        lambda img, p, rng: u8(f32(img) * np.asarray(p["gain"], np.float32)),
        note="black-body light 3000-15000 K against 6500 K, same brightness",
    ),
    "sepia": Op("colour", lambda rng: dict(alpha=_u(rng, 0.5, 1.0)), _sepia, note="sepia, mixed 50-100 %"),
    "solarize": Op(
        "colour",
        lambda rng: dict(threshold=int(rng.integers(100, 231))),
        _solarize,
        note="values above 100-230 inverted",
    ),
    "invert": Op("colour", lambda rng: {}, lambda img, p, rng: (255 - img).astype(np.uint8), note="255 - x"),
    "posterize": Op("colour", lambda rng: dict(bits=int(rng.integers(3, 7))), _posterize, note="3-6 bits per channel"),
    "equalize": Op(
        "colour",
        lambda rng: dict(mode=str(rng.choice(["lum", "rgb"])), alpha=_u(rng, 0.5, 1.0)),
        _equalize,
        _equalize_bind,
        "histogram equalisation (luminance or per channel), mixed 50-100 %",
    ),
    "equalize_lum": Op(
        "colour",
        lambda rng: dict(mode="lum", alpha=_u(rng, 0.5, 1.0)),
        _equalize,
        _equalize_bind,
        "histogram equalisation of the luminance only (hue kept; v8: colour ops only where instance ids tell the objects apart), mixed 50-100 %",
    ),
    "clahe": Op(
        "colour",
        lambda rng: dict(clip=_u(rng, 1.0, 4.0), tiles=int(rng.choice([4, 8]))),
        _clahe,
        note="CLAHE on Lab L, clip 1-4, 4x4 or 8x8 tiles (local, but no random pattern)",
    ),
    "exposure_matching": Op(
        "colour",
        lambda rng: dict(mean=_u(rng, 0.25, 0.65), std=_u(rng, 0.12, 0.28)),
        _exposure,
        _exposure_bind,
        "luminance brought to mean 0.25-0.65, spread 0.12-0.28",
    ),
    "clip_high": Op(
        "colour",
        lambda rng: dict(q=_u(rng, 0.9, 0.99)),
        _clip_high,
        _clip_high_bind,
        "highlights above the 90-99 % quantile clipped",
    ),
    "plasma_shadow": Op(
        "scene",
        lambda rng: dict(intensity=_u(rng, 0.3, 0.7), rough=_u(rng, 0.4, 0.7), cells=_u(rng, 1.5, 4.0)),
        _plasma_shadow,
        note="plasma-noise shadows, 30-70 % dark",
    ),
    "fog": Op(
        "scene",
        lambda rng: dict(density=_u(rng, 0.2, 0.6), grey=_u(rng, 0.7, 0.95), cells=_u(rng, 1.0, 3.0)),
        _fog,
        note="patchy haze 20-60 %",
    ),
    "snow": Op(
        "scene",
        lambda rng: dict(
            bleach=_u(rng, 0.1, 0.4), cover=_u(rng, 0.05, 0.35), cells=_u(rng, 3.0, 8.0), flakes=_u(rng, 0.0, 0.01)
        ),
        _snow,
        note="dark parts lifted 10-40 %, snow patches on 5-35 %, flakes on up to 1 %",
    ),
    "spatter": Op("scene", _spatter_sample, _spatter, note="rain drops or mud on 5-20 % of the lens"),
    "blur": Op("optics", _blur_sample, _blur, note="Gaussian 0.5-2.5, box 3-7, median 3-5 or motion 5-15 px"),
    "ringing": Op(
        "optics",
        lambda rng: dict(k=int(rng.choice([7, 9, 11, 13, 15])), cutoff=_u(rng, math.pi / 4, math.pi / 2)),
        _ringing,
        note="sinc low-pass 7-15 px, cutoff pi/4-pi/2: ringing and overshoot",
    ),
    "flatten": Op(
        "optics",
        lambda rng: dict(sc=_u(rng, 25, 80), ss=_u(rng, 3, 8), it=int(rng.integers(1, 3))),
        _flatten,
        note="bilateral filter 1-2 times: textures go, edges stay",
    ),
    "iso_noise": Op(
        "sensor",
        lambda rng: dict(shift=_u(rng, 0.01, 0.06), intensity=_u(rng, 0.2, 0.8)),
        _iso_noise,
        _iso_bind,
        "Poisson lightness noise + hue noise",
    ),
    "noise": Op("sensor", lambda rng: dict(sigma=_u(rng, 3, 12)), _noise, note="Gaussian noise sigma 3-12"),
    "salt_pepper": Op(
        "sensor",
        lambda rng: dict(amount=_u(rng, 0.01, 0.06), salt=_u(rng, 0.3, 0.7)),
        _salt_pepper,
        note="1-6 % of the pixels white or black",
    ),
    "kspace_spike": Op("sensor", _kspace_sample, _kspace_spike, note="1-3 k-space spikes: stripes over the picture"),
    "down_up": Op(
        "codec",
        lambda rng: dict(f=_u(rng, 1.5, 4.0), nearest=bool(rng.random() < 0.5)),
        _down_up,
        note="shrunk 1.5-4x and enlarged again (half of the time nearest)",
    ),
    "jpeg": Op("codec", lambda rng: dict(q=int(rng.integers(10, 61))), _jpeg, note="JPEG quality 10-60"),
}
SRC_OPS = dict(
    color=1.0,
    gray=0.2,
    contrast=0.6,
    channel_shuffle=0.1,
    hue_saturation=0.5,
    rgb_shift=0.3,
    planckian=0.4,
    sepia=0.08,
    solarize=0.08,
    invert=0.05,
    posterize=0.2,
    equalize=0.25,
    clahe=0.3,
    exposure_matching=0.4,
    clip_high=0.3,
    plasma_shadow=0.4,
    fog=0.3,
    snow=0.2,
    spatter=0.3,
    blur=0.8,
    ringing=0.3,
    flatten=0.5,
    iso_noise=0.4,
    noise=0.6,
    salt_pepper=0.2,
    kspace_spike=0.2,
    down_up=0.7,
    jpeg=0.6,
)
TGT_OPS = dict(
    color=1.0,
    gray=0.2,
    contrast=0.6,
    channel_shuffle=0.1,
    hue_saturation=0.6,
    rgb_shift=0.4,
    planckian=0.6,
    sepia=0.15,
    solarize=0.05,
    invert=0.05,
    posterize=0.15,
    equalize=0.2,
    clahe=0.2,
    exposure_matching=0.4,
)


def check_weights(table: dict, name: str = "ops") -> None:
    bad = sorted(set(table) - set(OPS))
    if bad:
        raise KeyError(f"{name}: unknown ops {bad}; known: {list(OPS)}")


@dataclasses.dataclass
class Group:
    ops: list = dataclasses.field(default_factory=list)
    key: tuple = (0,)
    simlook: dict | None = None
    bound: dict = dataclasses.field(default_factory=dict, repr=False)

    @classmethod
    def draw(
        cls, rng, weights: dict, k, key, simlook: bool = False, texture: float = 0.0, bg_flat: float = 0.0
    ) -> "Group":
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __bool__(self) -> bool:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __call__(
        self,
        img: Picture,
        iid: UInt8[np.ndarray, "H W"] | None = None,
        normal: Float[np.ndarray, "H W 3"] | None = None,
        normal_ok: Bool[np.ndarray, "H W"] | None = None,
    ) -> Picture:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
