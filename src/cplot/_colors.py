from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

# Lightness: |f| -> s in [0, 1]
# -----------------------------
# The scaling is fixed (no parameters) so that plots of different functions are
# directly comparable: the same lightness always means the same |f|. It is
#
#   s = 1/2 + x / (2 (4 + |x|)),   x = ln(r),
#
# or, equivalently,
#
#   s = 2 / (4 - ln(r))       for r <= 1,
#   s = 1 - 2 / (4 + ln(r))   for r >= 1.
#
# Properties:
#
#  * s(1/r) = 1 - s(r), so the inverse of a function is exactly as light as the
#    original function is dark. s(1) = 1/2.
#
#  * Near r = 1, the slope is ds/dx = 1/8, the same as for r^a / (r^a + 1) with
#    a = 1/2.
#
#  * The tails are fat: 1 - s ~ 2 / ln(r) instead of 1 - s ~ r^(-a). Lightness keeps
#    changing over the entire range of double precision, and pure black / pure white
#    (in 8-bit sRGB) are reserved for exactly 0 / infinity.
#
#  * It is one end of the family
#
#      s = 1/2 + x / (2 (4 - b + sqrt(b^2 + x^2))),   0 <= b <= 4,
#
#    all members of which have the same slope at r = 1. The smaller b, the fatter the
#    tails. An earlier version used b = 2, whose dark and light regions are harder to
#    read, e.g., for the gamma function. For b = 0, the second derivative jumps at
#    r = 1; this is not visible in plots.
#
# s is mapped to the toe-corrected OKLab lightness L_r (Ottosson,
# <https://bottosson.github.io/posts/colorpicker/#intermission---a-new-lightness-estimate-for-oklab>),
# which is closer to perceived lightness than OKLab's L, in particular for dark
# colors, via L_r = s^p with p = ln(0.6) / ln(0.5). This keeps 0 -> black and
# infinity -> white, but puts |f| = 1 at L_r = 0.6 instead of 0.5. Two reasons:
#
#  * L_r is made to match CIELAB's L*, and L* = 50 looks darker than halfway between
#    black and white according to CIECAM16. With this p, the CIECAM16 lightness J of
#    the greys (average surround, mid-grey background, Y_b = 20) is almost exactly
#    100 s: they differ by less than 3, most around s = 0.07, where the greys are
#    slightly lighter than J = 100 s. In particular, |f| = 1 is at J = 50, so the
#    symmetry s(1/r) = 1 - s(r) approximately carries over to J. (On a white
#    background, J is lower, e.g., 41 at |f| = 1.)
#
#  * Colors are a bit lighter, which helps the warm hues (orange, yellow) that look
#    brown/olive when dark.
#
# Hue: arg -> hue
# ---------------
# Positive real values are red (the OKLab hue of sRGB red, 29°); the hue runs in the
# conventional direction red -> yellow -> green -> cyan -> blue -> magenta, so
# +i is yellow-olive, -1 teal, -i violet.
#
# The argument is simply added to the hue. OKLab's hue circle is not perfectly even:
# measured in CAM16-UCS, the speed of color change on |f| = 1 varies between 0.88 and
# 1.07 times its mean. This is hardly visible in plots and not worth a correction
# table.
#
# Equal luminance across hues
# ---------------------------
# At a given |f|, all hues get the same relative luminance Y as the grey of that
# lightness: each color is scaled in linear light (XYZ) by Y_grey / Y. Since OKLab is
# homogeneous (scaling XYZ by t scales L, a, b by t^(1/3)), this keeps the OKLab hue
# exactly and changes L and chroma by at most ~2%.
#
# Why luminance and not perceived lightness: An earlier version instead equalized
# Hellwig 2022 J_HK, which includes the Helmholtz-Kohlrausch effect (saturated blues
# and magentas look brighter than a grey of the same luminance). That makes large
# areas of equal |f| look equally light, but it does so by lowering the luminance of
# blue/violet and raising that of yellow/green. The visual system locates small
# features (dots, edges) mostly with its luminance channel, though, whose spatial
# resolution is much higher than that of the color channels that carry the H-K
# effect. Around a zero (or pole) of a function that is real on the real axis, one
# side of the axis gets the yellow/green half of the hue circle and the other side
# the blue/violet half, and which side is which alternates from one zero to the
# next. With the J_HK correction, the dark (light) dots of zeros (poles) on the real
# axis were visibly pulled toward the lower-luminance side and appeared to jiggle up
# and down along the axis, e.g., for sin(2 pi z) or the Hurwitz zeta function.
# Equal luminance puts them back on the axis. The price is a slight (Hellwig J_HK
# spread ~7 instead of ~0 at |f| = 1) Helmholtz-Kohlrausch unevenness of large areas:
# blue/teal regions look a little lighter than yellow/olive ones of the same |f|.


def scale_abs(r: ArrayLike) -> np.ndarray:
    """Map |f| in [0, infinity] to lightness s in [0, 1], s(1/r) = 1 - s(r)."""
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore"):
        return scale_log_abs(np.log(r))


def scale_log_abs(x: ArrayLike) -> np.ndarray:
    """scale_abs(exp(x)); also for |f| beyond the floating point range."""
    x = np.asarray(x, dtype=float)
    # distance from black (x <= 0) or white (x > 0)
    d = 2.0 / (4.0 + np.abs(x))
    return np.where(x > 0, 1.0 - d, d)


def scale_abs_inv(s: ArrayLike) -> np.ndarray:
    """Inverse of scale_abs."""
    s = np.asarray(s, dtype=float)
    with np.errstate(divide="ignore", over="ignore"):
        return np.exp(np.where(s > 0.5, 2.0 / (1.0 - s) - 4.0, 4.0 - 2.0 / s))


def _toe_inv(lr: np.ndarray) -> np.ndarray:
    # Ottosson's toe, inverse: toe-corrected lightness L_r -> OKLab L
    k1 = 0.206
    k2 = 0.03
    k3 = (1.0 + k1) / (1.0 + k2)
    return (lr * lr + k1 * lr) / (k3 * (lr + k2))


_HUE_OFFSET = np.deg2rad(29.0)
_LIGHTNESS_EXPONENT = np.log(0.6) / np.log(0.5)


def lightness_r(s: ArrayLike) -> np.ndarray:
    """Toe-corrected OKLab lightness L_r that get_srgb1 uses for scaled |f| = s."""
    return np.asarray(s, dtype=float) ** _LIGHTNESS_EXPONENT


def srgb1_grey(lr: ArrayLike) -> np.ndarray:
    """sRGB value (in [0, 1]) of the grey with toe-corrected OKLab lightness lr."""
    lr = np.asarray(lr, dtype=float)
    lab = np.array([_toe_inv(lr), np.zeros_like(lr), np.zeros_like(lr)])
    return xyz100_to_srgb1(oklab_to_xyz100(lab))[1]


def get_srgb1(
    z: ArrayLike,
    abs_scaling: Callable[[np.ndarray], np.ndarray] | None = None,
    saturation_adjustment: float = 1.28,
) -> np.ndarray:
    z = np.asarray(z)

    angle = np.arctan2(z.imag, z.real)
    absval = np.abs(z)
    absval_scaled = scale_abs(absval) if abs_scaling is None else abs_scaling(absval)

    # We may have NaNs, so don't be too strict here.
    # assert np.all(absval_scaled >= 0)
    # assert np.all(absval_scaled <= 1)

    # from .create import find_max_srgb_radius
    # r0 = find_max_srgb_radius(oklab, L=0.5)
    r0 = 0.08499547839164734
    r0 *= saturation_adjustment

    hue = angle + _HUE_OFFSET
    # Map (r, angle) to a point in the color space; bicone mapping similar to what
    # HSL looks like <https://en.wikipedia.org/wiki/HSL_and_HSV>.
    chroma_weight = 1.0 - 2.0 * abs(absval_scaled - 0.5)
    rd = r0 * chroma_weight
    lightness = _toe_inv(lightness_r(absval_scaled))
    ok_coords = np.array(
        [
            lightness,
            rd * np.cos(hue),
            rd * np.sin(hue),
        ]
    )
    xyz100 = _equal_luminance(oklab_to_xyz100(ok_coords), lightness)
    srgb1 = xyz100_to_srgb1(xyz100)

    return np.moveaxis(srgb1, 0, -1)


# OKLab -> XYZ100 <https://bottosson.github.io/posts/oklab/>
# fmt: off
_OKLAB_M1 = np.array([
    [0.8189330101, 0.3618667424, -0.1288597137],
    [0.0329845436, 0.9293118715, 0.0361456387],
    [0.0482003018, 0.2643662691, 0.6338517070],
])
_OKLAB_M2 = np.array([
    [0.2104542553, +0.7936177850, -0.0040720468],
    [+1.9779984951, -2.4285922050, +0.4505937099],
    [+0.0259040371, +0.7827717662, -0.8086757660],
])
# fmt: on
_OKLAB_M1_INV = np.linalg.inv(_OKLAB_M1)
_OKLAB_M2_INV = np.linalg.inv(_OKLAB_M2)


def _equal_luminance(xyz100: np.ndarray, L0: ArrayLike) -> np.ndarray:
    """Scale the colors xyz100 to the luminance of the OKLab grey (L0, 0, 0)."""
    # OKLab is normalized such that the grey of lightness L has Y = 100 L^3
    y_grey = 100.0 * np.asarray(L0) ** 3
    with np.errstate(divide="ignore", invalid="ignore"):
        # Y == 0 only for black, which needs no scaling
        return xyz100 * np.where(xyz100[1] > 0, y_grey / xyz100[1], 1.0)


def _xyz100_to_srgb_linear_matrix() -> np.ndarray:
    # https://en.wikipedia.org/wiki/SRGB#The_forward_transformation_(CIE_XYZ_to_sRGB)
    # https://www.color.org/srgb.pdf
    # xyY of the sRGB primaries (columns: R, G, B)
    x, y, Y = np.array(
        [[0.64, 0.30, 0.15], [0.33, 0.60, 0.06], [0.2126, 0.7152, 0.0722]]
    )
    srgb_linear_to_xyz100 = np.array([Y / y * x, Y, Y / y * (1 - x - y)]) * 100
    # The above values are given only approximately, resulting in the fact that
    # SRGB(1.0, 1.0, 1.0) is only approximately mapped into the reference whitepoint
    # D65. Add a correction here.
    whitepoint_d65 = np.array([95.047, 100, 108.883])
    srgb_linear_to_xyz100 *= (whitepoint_d65 / srgb_linear_to_xyz100.sum(axis=1))[
        :, None
    ]
    return np.linalg.inv(srgb_linear_to_xyz100)


_XYZ100_TO_SRGB_LINEAR = _xyz100_to_srgb_linear_matrix()


def oklab_to_xyz100(lab: np.ndarray) -> np.ndarray:
    lms = np.tensordot(_OKLAB_M2_INV, lab, axes=1) ** 3
    return np.tensordot(_OKLAB_M1_INV, lms, axes=1) * 100


def xyz100_to_srgb_linear(xyz: np.ndarray) -> np.ndarray:
    return np.tensordot(_XYZ100_TO_SRGB_LINEAR, xyz, axes=1).clip(0.0, 1.0)


def xyz100_to_srgb1(xyz: np.ndarray) -> np.ndarray:
    srgb = xyz100_to_srgb_linear(xyz)
    # gamma correction
    return np.where(srgb <= 0.0031308, 12.92 * srgb, 1.055 * srgb ** (1 / 2.4) - 0.055)
