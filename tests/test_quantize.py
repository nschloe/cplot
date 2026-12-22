import matplotlib.pyplot as plt
import numpy as np
import pytest

import cplot
from cplot._main import _get_z_grid_for_image
from cplot._quantize import quantize

Z = _get_z_grid_for_image((-2, 2, 400), (-2, 2, 400))


def test_off_is_identity():
    assert quantize(Z) is Z


@pytest.mark.parametrize("factor", [2, 3, 10])
def test_abs_steps(factor):
    fz = Z**2
    q = quantize(fz, abs_step_factor=factor)
    # arg is untouched
    mask = np.abs(fz) > 0
    assert np.allclose(np.angle(q[mask] / fz[mask]), 0.0, atol=1e-12)
    # away from the edges and from the zero, |q| is the (log) band center
    u = np.log(np.abs(fz)) / np.log(factor)
    uq = np.log(np.abs(q)) / np.log(factor)
    dist = np.abs(u - np.round(u))
    inner = (dist > 0.1) & (np.abs(fz) > 0.3)
    assert np.allclose(uq[inner], np.floor(u[inner]) + 0.5)


@pytest.mark.parametrize("n", [4, 7, 16])
def test_arg_steps(n):
    q = quantize(Z, num_arg_steps=n)
    assert np.allclose(np.abs(q), np.abs(Z))
    v = np.angle(Z) / (2 * np.pi) * n
    vq = np.angle(q) / (2 * np.pi) * n
    dist = np.abs(v - np.round(v))
    inner = (dist > 0.1) & (np.abs(Z) > 0.5)
    # sector centers (mod n)
    d = vq[inner] - (np.floor(v[inner]) + 0.5)
    assert np.allclose(d - n * np.round(d / n), 0.0, atol=1e-12)
    # exactly n colors far away from the edges
    centers = np.unique(np.round(np.mod(vq[inner], n), 6))
    assert len(centers) == n


def test_special_values():
    fz = Z.copy()
    fz[0, 0] = 0.0
    fz[0, 1] = np.inf
    fz[0, 2] = np.nan
    q = quantize(fz, num_arg_steps=8, abs_step_factor=2)
    assert q[0, 0] == 0.0
    assert np.isinf(q[0, 1])
    assert np.isnan(q[0, 2])
    assert np.all(np.isfinite(q[1:]))


def test_constant():
    fz = np.full((10, 10), 2.0 + 0j)
    q = quantize(fz, num_arg_steps=8, abs_step_factor=2)
    assert np.all(np.isfinite(q))


def test_dense_steps_fade_out():
    # exp(1/z) near 0: steps would be much denser than a pixel -> unquantized
    with np.errstate(all="ignore"):
        fz = np.exp(1 / Z)
    q = quantize(fz, num_arg_steps=16, abs_step_factor=2)
    near = (np.abs(Z) < 0.05) & np.isfinite(fz)
    assert np.allclose(q[near], fz[near])


@pytest.mark.parametrize(
    "kwargs", [{"num_arg_steps": -1}, {"num_arg_steps": 2.5}, {"abs_step_factor": 1}]
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        quantize(Z, **kwargs)


def _colorbar(dpi=100, **kwargs):
    fig = plt.figure(dpi=dpi)
    cplot.plot(lambda z: np.sin(z**3) / z, (-2, 2), (-2, 2), **kwargs)
    fig.canvas.draw()
    (cax,) = fig.axes[1:]
    rgba = np.asarray(cax.images[0].get_array())  # bottom row (arg = -pi) first
    plt.close(fig)
    return cax, rgba


def _unique_colors(a):
    return np.unique(np.round(a[..., :3], 4), axis=0, return_counts=True)


def test_colorbar_quantized():
    # the bar is narrow: at low resolution, the abs steps fade out like they do in
    # the plot where they get too narrow
    cax, rgba = _colorbar(dpi=400, num_arg_steps=12, abs_step_factor=2)
    ny, nx = rgba.shape[:2]
    # along arg, at |f| = 1 (middle column): exactly 12 hues (plus antialiasing pixels)
    _, counts = _unique_colors(rgba[:, nx // 2])
    assert np.sum(counts > 6) == 12
    # along abs, at fixed arg: stepped, too
    _, counts = _unique_colors(rgba[ny // 4])
    assert np.sum(counts > 1) >= 3


def test_colorbar_unquantized():
    cax, rgba = _colorbar()
    ny, nx = rgba.shape[:2]
    _, counts = _unique_colors(rgba[:, nx // 2])
    assert np.all(counts <= 2)
    # dark on the left (0), light on the right (infinity)
    assert rgba[ny // 2, 0, :3].max() < 0.1
    assert rgba[ny // 2, -1, :3].min() > 0.9


def test_colorbar_ticks():
    cax, _ = _colorbar(abs_step_factor=2)
    assert [t.get_text() for t in cax.get_xticklabels()] == ["$0$", "$1$", "$\\infty$"]
    assert np.allclose(cax.get_xticks(), [0.0, 0.5, 1.0])
    assert np.allclose(cax.get_yticks(), np.pi * np.array([-1, -0.5, 0, 0.5, 1]))
    assert cax.get_xlabel() == "abs"
    assert [t.get_text() for t in cax.texts] == ["arg"]


def test_colorbar_narrow_drops_one():
    # short plot, narrow bar: no room for the 1 between 0 and infinity
    fig = plt.figure(figsize=(8, 2), dpi=100)
    cplot.plot(np.sin, (-3, 3), (-1, 1))
    fig.canvas.draw()
    cax = fig.axes[1]
    assert np.allclose(cax.get_xticks(), [0.0, 1.0])
    assert [t.get_text() for t in cax.get_xticklabels()] == ["$0$", "$\\infty$"]
    # all colors are defined, also in the outermost pixels
    assert np.all(np.asarray(cax.images[0].get_array())[..., 3] == 1.0)


def test_colorbar_grey():
    # without colors, arg is invisible: no arg ticks
    cax, rgba = _colorbar(saturation_adjustment=0.0)
    assert len(cax.get_yticks()) == 0
    assert not cax.texts


def test_colorbar_deprecated_pairs():
    with pytest.warns(DeprecationWarning, match="add_colorbars"):
        cplot.plot(np.sin, (-1, 1), (-1, 1), add_colorbars=(True, False))
    assert len(plt.gcf().axes) == 2
    plt.figure()
    with pytest.warns(DeprecationWarning, match="colorbar_pad"):
        cplot.plot(np.sin, (-1, 1), (-1, 1), colorbar_pad=(0.3, 0.2))


def test_round_off_on_abs_edge():
    # |f| = 1 up to round-off, right on a step edge: no speckle
    fz = Z / np.abs(Z)
    assert np.ptp(np.abs(fz)) > 0
    q = quantize(fz, abs_step_factor=2)
    assert np.allclose(q, fz, rtol=0, atol=1e-8)


def test_round_off_on_arg_edge():
    # arg f = 0 up to round-off, right on a step edge: no speckle
    fz = np.sin(Z) ** 2 + np.cos(Z) ** 2
    assert np.ptp(np.angle(fz)) > 0
    q = quantize(fz, num_arg_steps=8)
    assert np.allclose(q, fz, rtol=0, atol=1e-8)
