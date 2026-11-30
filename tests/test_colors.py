import numpy as np

import cplot
from cplot._colors import (
    _CORRECTION_T,
    _HUE_CORRECTION,
    _LIGHTNESS_CORRECTION,
    lightness_r,
    srgb1_grey,
)

R = 10.0 ** np.linspace(-30, 30, 241)


def test_scale_abs_symmetry():
    s = cplot.scale_abs(R)
    assert np.all(np.diff(s) > 0)
    assert np.allclose(cplot.scale_abs(1 / R), 1 - s, atol=1e-15)


def test_scale_abs_special_values():
    s = cplot.scale_abs(np.array([0.0, 1.0, np.inf, np.nan]))
    assert s[0] == 0.0
    assert s[1] == 0.5
    assert s[2] == 1.0
    assert np.isnan(s[3])


def test_scale_abs_inv():
    assert np.allclose(cplot.scale_abs_inv(cplot.scale_abs(R)), R, rtol=1e-10)


def test_black_and_white_reserved():
    # 0 and infinity are exactly black and white; nothing in a wide range around
    # |f| = 1 is (in 8-bit sRGB)
    phi = np.exp(1j * np.linspace(-np.pi, np.pi, 64, endpoint=False))
    assert np.all(cplot.get_srgb1(np.array([0.0])) == 0.0)
    assert np.all(np.round(255 * cplot.get_srgb1(np.array([np.inf]))) == 255)
    for r in 10.0 ** np.arange(-100, 101, 10):
        rgb = np.round(255 * cplot.get_srgb1(r * phi))
        assert not np.any(np.all(rgb == 0, axis=-1))
        assert not np.any(np.all(rgb == 255, axis=-1))


def test_nan():
    assert np.all(np.isnan(cplot.get_srgb1(np.array([np.nan + 0j]))))


def test_red_at_one():
    r, g, b = cplot.get_srgb1(np.array([1.0 + 0j]))[0]
    assert r > g and r > b
    # the hue correction leaves arg 0 in place
    assert np.interp(0.0, _CORRECTION_T, _HUE_CORRECTION, period=2 * np.pi) == 0.0


def test_conventional_direction():
    # red -> yellow -> green -> cyan -> blue -> magenta when going counterclockwise
    rgb = cplot.get_srgb1(np.array([1, 1j, -1, -1j]))
    one, i, minus_one, minus_i = rgb
    assert i[1] > i[2]  # +i: yellowish (more green than blue)
    assert minus_one[0] < minus_one[1] and minus_one[0] < minus_one[2]  # -1: cyan
    assert minus_i[2] > minus_i[1]  # -i: blue-violet


def test_correction_tables():
    for table in (_HUE_CORRECTION, _LIGHTNESS_CORRECTION):
        assert table.shape == _CORRECTION_T.shape
        assert np.all(np.abs(table) < 0.15)


def test_grey_colorbar_is_grey():
    s = np.linspace(0, 1, 11)
    rgb = cplot.get_srgb1(np.ones(11), abs_scaling=lambda _: s, saturation_adjustment=0)
    assert np.allclose(rgb[:, 0], rgb[:, 1], atol=1e-3)
    assert np.allclose(rgb[:, 1], rgb[:, 2], atol=1e-3)
    assert np.allclose(rgb[:, 1], srgb1_grey(lightness_r(s)), atol=1e-3)


def test_constant_function():
    cplot.plot(lambda z: 2.0, (-1, 1, 20), (-1, 1, 20))


def test_plot_phase_is_arg():
    assert cplot.plot_phase is cplot.plot_arg
