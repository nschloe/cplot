import matplotlib.pyplot as plt
import numpy as np
import pytest

import cplot
from cplot._main import _image


def image(f, x_range, y_range, supersampling=4):
    """RGBA image of f with a fixed number of pixels, top row first."""
    return _image(f, x_range, y_range, 0, 0, 1.28, supersampling)[::-1]


def test_basic():
    def f(z):
        return np.sin(z**3) / z

    cplot.plot(f, (-2.0, +2.0), (-2.0, +2.0))
    # f is evaluated at draw time
    plt.gcf().canvas.draw()


def test_keyword_only():
    with pytest.raises(TypeError):
        cplot.plot(np.sin, (-1, 1), (-1, 1), 8)


def test_plotter():
    p = cplot.Plotter((-1, 1, 20), (-1, 1, 30))
    assert p.Z.shape == (30, 20)
    p.plot(np.sin(p.Z), num_arg_steps=8, abs_step_factor=2)
    # constants broadcast
    p.plot(2.0, add_colorbars=False)


def test_pixel_count_deprecated():
    with pytest.warns(DeprecationWarning, match="figure size and dpi"):
        cplot.plot(np.sin, (-1, 1, 20), (-1, 1, 20))
    # still works
    assert plt.gcf().axes[0].get_images()[0].get_array().shape == (20, 20, 4)


def test_image():
    # f is evaluated at the pixel centers
    rgba = image(lambda z: z, (-1, 1, 4), (-1, 1, 3), supersampling=1)
    assert rgba.shape == (3, 4, 4)
    x = np.array([-0.75, -0.25, 0.25, 0.75])
    y = np.array([2 / 3, 0, -2 / 3])
    expected = cplot.get_srgb1(x[None, :] + 1j * y[:, None])
    assert np.allclose(rgba[..., :3], expected)
    assert np.all(rgba[..., 3] == 1.0)


def test_image_same_as_plot():
    # the fixed-resolution plot shows exactly these colors
    rgba = image(np.sin, (-2, 2, 30), (-1, 1, 15))
    with pytest.warns(DeprecationWarning):
        cplot.plot(np.sin, (-2, 2, 30), (-1, 1, 15), add_colorbars=False)
    shown = plt.gcf().axes[0].get_images()[0].get_array()  # bottom row first
    assert np.array_equal(rgba, shown[::-1])


def test_nan_is_transparent():
    rgba = image(lambda z: np.where(z.real > 0, z, np.nan), (-1, 1, 20), (-1, 1, 20))
    assert np.all(rgba[:, :10, 3] == 0.0)
    assert np.all(rgba[:, 10:, 3] == 1.0)


def test_supersampling_smooth_unchanged():
    # slowly varying colors: no pixel needs refinement, the result is unchanged
    a = image(np.exp, (-1, 1, 30), (-1, 1, 30), supersampling=1)
    b = image(np.exp, (-1, 1, 30), (-1, 1, 30), supersampling=4)
    assert np.array_equal(a, b)


def test_supersampling_averages_in_linear_light():
    # the middle pixel is half 0 (black), half infinity (white): it must have half the
    # luminance of white, i.e., sRGB ~0.735, not 0.5
    with np.errstate(divide="ignore"):
        rgba = image(
            lambda z: np.where(z.real > 0, np.inf, 0.0), (-1, 1, 5), (-1, 1, 1)
        )
    mid = rgba[0, 2, :3]
    lin = np.where(mid <= 0.04045, mid / 12.92, ((mid + 0.055) / 1.055) ** 2.4)
    assert np.allclose(lin, 0.5, atol=1e-3)


def test_supersampling_nan_edge():
    # the middle pixel is half nan: half transparent, with the color of the other half
    rgba = image(lambda z: np.where(z.real > 0, 1.0, np.nan), (-1, 1, 5), (-1, 1, 1))
    assert np.isclose(rgba[0, 2, 3], 0.5)
    assert np.allclose(rgba[0, 2, :3], cplot.get_srgb1(np.array([1.0]))[0])


def test_supersampling_invalid():
    for value in [0, 2.5, -1]:
        with pytest.raises(ValueError):
            cplot.plot(np.sin, (-1, 1), (-1, 1), supersampling=value)


def _canvas_and_image(dpi):
    fig = plt.figure(dpi=dpi)
    cplot.plot(lambda z: np.sin(5 * z) / z, (-2, 2), (-1, 1.5), add_colorbars=False)
    ax = fig.axes[0]
    ax.set_axis_off()  # nothing drawn on top of the image's edges
    fig.canvas.draw()
    canvas = np.asarray(fig.canvas.buffer_rgba()).astype(int)
    im = ax.images[0]
    x0, x1, y0, y1, nx, ny = im._render_key
    (px0, _), (_, py1) = ax.transData.transform([(x0, y0), (x1, y1)])
    plt.close(fig)
    return canvas, im.get_array(), int(round(px0)), canvas.shape[0] - int(round(py1))


@pytest.mark.parametrize("dpi", [72, 100, 173])
def test_pixel_exact(dpi):
    # without a pixel count, the image is rendered at the size it has on the canvas:
    # the canvas pixels are exactly the rendered colors, no resampling
    canvas, data, c0, r0 = _canvas_and_image(dpi)
    data = np.round(np.asarray(data)[::-1] * 255).astype(int)
    ny, nx = data.shape[:2]
    region = canvas[r0 : r0 + ny, c0 : c0 + nx]
    # the axes clip the outermost (partial) pixel rows/columns
    assert np.abs(region[1:-1, 1:-1, :3] - data[1:-1, 1:-1, :3]).max() <= 1


def test_savefig_dpi_rerenders(tmp_path):
    fig = plt.figure(dpi=100)
    cplot.plot(np.sin, (-2, 2), (-2, 2), add_colorbars=False)
    im = fig.axes[0].images[0]
    fig.savefig(tmp_path / "a.png")
    nx_100 = im._render_key[4]
    fig.savefig(tmp_path / "b.png", dpi=200)
    nx_200 = im._render_key[4]
    plt.close(fig)
    assert abs(nx_200 - 2 * nx_100) <= 2


def test_range_validation():
    with pytest.raises(ValueError):
        cplot.plot(np.sin, (-1, 1), (-1, 1, 10))
    with pytest.raises(ValueError):
        cplot.plot(np.sin, (1, -1), (-1, 1))


def test_current_axes():
    # plt.title() etc. after plot() must apply to the plot, not to the colorbar
    cplot.plot(np.sin, (-1, 1), (-1, 1))
    assert plt.gca() is plt.gcf().axes[0]
    plt.figure()
    p = cplot.Plotter((-1, 1, 10), (-1, 1, 10))
    p.plot(p.Z)
    assert plt.gca() is plt.gcf().axes[0]


@pytest.mark.parametrize("invert_x", [False, True])
@pytest.mark.parametrize("invert_y", [False, True])
def test_inverted_axes(invert_x, invert_y):
    fig = plt.figure()
    cplot.plot(lambda z: z, (-1, 1), (-1, 1), add_colorbars=False)
    ax = fig.axes[0]
    ax.set_axis_off()
    if invert_x:
        ax.invert_xaxis()
    if invert_y:
        ax.invert_yaxis()
    fig.canvas.draw()
    canvas = np.asarray(fig.canvas.buffer_rgba())
    for z in [0.5 + 0.6j, -0.5 + 0.6j, 0.5 - 0.6j, -0.5 - 0.6j]:
        px, py = ax.transData.transform((z.real, z.imag))
        color = canvas[canvas.shape[0] - 1 - int(py), int(px), :3] / 255
        assert np.allclose(color, cplot.get_srgb1(z), atol=0.02)
