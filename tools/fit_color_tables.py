"""Fit cplot's hue correction table _HUE_CORRECTION.

On the circle |f| = 1, cplot's colors are OKLab colors of lightness toe_inv(0.6) and
constant chroma, scaled to the luminance of the grey of that lightness (see
_equal_luminance). This script finds, at 64 equidistant arguments, a hue offset such
that neighboring arguments are equally far apart in CAM16-UCS (even "speed" of color
change around the circle); arg 0 stays in place. The luminance scaling depends on the
hue, so the fit is iterated. Rerun this when the hue offset, the lightness at
|f| = 1, or the chroma in cplot/_colors.py changes, and paste the printed table into
_colors.py.

It also reports the spread of Hellwig 2022 J_HK (perceived lightness including the
Helmholtz-Kohlrausch effect) around the circle; it is not zero since cplot equalizes
luminance instead (see the comments in _colors.py for why).

    uv run --with colour-science tools/fit_color_tables.py
"""

import colour
import numpy as np

from cplot._colors import (
    _HUE_OFFSET,
    _LIGHTNESS_EXPONENT,
    _equal_luminance,
    _toe_inv,
    oklab_to_xyz100,
    xyz100_to_srgb1,
)

CHROMA = 0.08499547839164734 * 1.28  # r0 * default saturation_adjustment
L0 = _toe_inv(0.5**_LIGHTNESS_EXPONENT)  # OKLab L at |f| = 1
M = 64
T = np.linspace(-np.pi, np.pi, M, endpoint=False)

XYZ_W = (
    colour.xy_to_XYZ(
        colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
    )
    * 100
)
# typical office viewing: 64 lux adapting field, 20% grey background
VC = dict(XYZ_w=XYZ_W, L_A=64 / np.pi * 0.2, Y_b=20)


def appearance(rgb):
    """sRGB1 -> (Hellwig 2022 J_HK, CAM16-UCS J'a'b')."""
    with colour.utilities.suppress_warnings(colour_usage_warnings=True):
        XYZ = colour.sRGB_to_XYZ(rgb) * 100
        hw = colour.XYZ_to_Hellwig2022(
            XYZ, surround=colour.VIEWING_CONDITIONS_HELLWIG2022["Average"], **VC
        )
        c16 = colour.XYZ_to_CAM16(
            XYZ, surround=colour.VIEWING_CONDITIONS_CAM16["Average"], **VC
        )
        ucs = colour.JMh_CAM16_to_CAM16UCS(np.stack([c16.J, c16.M, c16.h], axis=-1))
    return hw.J_HK, ucs


def colors(arg, dh):
    h = arg + np.interp(arg, T, dh, period=2 * np.pi) + _HUE_OFFSET
    lab = np.array([np.full_like(arg, L0), CHROMA * np.cos(h), CHROMA * np.sin(h)])
    xyz100 = _equal_luminance(oklab_to_xyz100(lab), L0)
    return np.clip(np.moveaxis(xyz100_to_srgb1(xyz100), 0, -1), 0, 1)


def periodic(x, y):
    return (
        np.concatenate([x - 2 * np.pi, x, x + 2 * np.pi]),
        np.concatenate([y - 2 * np.pi, y, y + 2 * np.pi]),
    )


def fit(iterations=4):
    a = np.linspace(-np.pi, np.pi, 4097)
    dh = np.zeros(M)
    for _ in range(iterations):
        # even speed: reparametrize the circle by CAM16-UCS arc length
        _, ucs = appearance(colors(a, dh))
        arc = np.concatenate(
            [[0], np.cumsum(np.linalg.norm(np.diff(ucs, axis=0), axis=1))]
        )
        target = -np.pi + arc / arc[-1] * 2 * np.pi
        target -= np.interp(0.0, a, target)  # keep arg 0 fixed
        hue = a + np.interp(a, T, dh, period=2 * np.pi)
        dh = np.interp(T, *periodic(target, hue)) - T
    return dh


def report(dh):
    x = np.linspace(-np.pi, np.pi, 1440, endpoint=False)
    J, ucs = appearance(colors(x, dh))
    step = np.linalg.norm(np.roll(ucs, -1, axis=0) - ucs, axis=1)
    step /= step.mean()
    w = 20  # 5° windows
    smooth = np.convolve(np.concatenate([step[-w:], step, step[:w]]), np.ones(w) / w)
    smooth = smooth[2 * w - 1 : -w]
    print(f"speed (5° windows): {smooth.min():.3f}-{smooth.max():.3f}")
    print(f"J_HK: {J.min():.2f}-{J.max():.2f}")


def fmt(name, v):
    rows = [", ".join(f"{q:+.5f}" for q in v[i : i + 8]) for i in range(0, len(v), 8)]
    return f"{name} = np.array([\n" + "".join(f"    {r},\n" for r in rows) + "])"


if __name__ == "__main__":
    dh = fit()
    report(dh)
    print(fmt("_HUE_CORRECTION", dh))
