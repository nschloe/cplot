from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ._colors import get_srgb1, scale_abs_inv, scale_log_abs
from ._quantize import _check, quantize


def _get_z_grid_for_image(
    xspec: tuple[float, float, int], yspec: tuple[float, float, int]
) -> np.ndarray:
    xmin, xmax, nx = xspec
    ymin, ymax, ny = yspec
    assert xmin < xmax
    assert ymin < ymax

    hx = (xmax - xmin) / nx
    x = np.linspace(xmin + hx / 2, xmax - hx / 2, nx)
    hy = (ymax - ymin) / ny
    y = np.linspace(ymin + hy / 2, ymax - hy / 2, ny)

    X = np.meshgrid(x, y)
    return X[0] + 1j * X[1]


def _plot_colors(
    fz,
    extent,
    saturation_adjustment: float = 1.28,
):
    rgb_vals = get_srgb1(
        fz,
        saturation_adjustment=saturation_adjustment,
    )

    # set nan values to white
    assert rgb_vals.shape[-1] == 3
    is_nan = np.any(np.isnan(rgb_vals), axis=-1)
    rgb_vals[is_nan] = [1.0, 1.0, 1.0]

    plt.imshow(
        rgb_vals,
        extent=extent,
        # Don't use "nearest" interpolation, it creates color blocking artifacts:
        # <https://github.com/matplotlib/matplotlib/issues/21499>
        # interpolation="nearest",
        origin="lower",
        aspect="equal",
    )


# number of color samples along the colorbars; quantized like an image column with
# this many pixels
_COLORBAR_SAMPLES = 512


def _add_colorbar_arg(cax, saturation_adjustment: float, num_arg_steps: int = 0):
    # arg colorbar
    # create new colormap
    z = np.exp(1j * np.linspace(-np.pi, np.pi, _COLORBAR_SAMPLES))
    z = quantize(z[:, None], num_arg_steps=num_arg_steps)[:, 0]
    rgb_vals = get_srgb1(
        z,
        abs_scaling=lambda z: np.full_like(z, 0.5),
        saturation_adjustment=saturation_adjustment,
    )
    rgba_vals = np.pad(rgb_vals, ((0, 0), (0, 1)), constant_values=1.0)
    newcmp = colors.ListedColormap(rgba_vals)
    #
    norm = colors.Normalize(vmin=-np.pi, vmax=np.pi)

    cb1 = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=newcmp), cax=cax)

    cb1.set_label("arg", rotation=0, ha="center", va="top")
    cb1.ax.yaxis.set_label_coords(0.5, -0.03)
    cb1.set_ticks([-np.pi, -np.pi / 2, 0, +np.pi / 2, np.pi])
    cb1.set_ticklabels(
        [r"$-\pi$", r"$-\dfrac{\pi}{2}$", "$0$", r"$\dfrac{\pi}{2}$", r"$\pi$"]
    )


def _add_colorbar_abs(cax, abs_step_factor: float = 0):
    # abs colorbar; use the actual (grey) lightness values of the plot
    s = np.linspace(0.0, 1.0, _COLORBAR_SAMPLES)
    r = scale_abs_inv(s)
    r = np.real(quantize(r[:, None].astype(complex), abs_step_factor=abs_step_factor))
    greys = get_srgb1(r[:, 0], saturation_adjustment=0.0)
    greys = np.pad(greys, ((0, 0), (0, 1)), constant_values=1.0)
    norm = colors.Normalize(vmin=0, vmax=1)
    cb0 = plt.colorbar(
        cm.ScalarMappable(norm=norm, cmap=colors.ListedColormap(greys)),
        cax=cax,
    )
    cb0.set_label("abs", rotation=0, ha="center", va="top")
    cb0.ax.yaxis.set_label_coords(0.5, -0.03)

    # Ticks at powers of the step factor (i.e., at step edges), or of 10 without
    # quantization. Because of the fat tails of the lightness scaling, the exponents
    # grow along the bar (e.g., 1, 3, 10, 30) so that the ticks cover all of it.
    base = abs_step_factor if abs_step_factor else 10
    ks = _abs_tick_exponents(base)
    ks = [-k for k in reversed(ks)] + [0] + ks
    cb0.set_ticks([0.0, *scale_log_abs(np.array(ks) * np.log(base)), 1.0])
    cb0.set_ticklabels(["$0$", *[_power_label(base, k) for k in ks], "$\\infty$"])


# where the positive abs ticks should be on the colorbar (|f| = 1 is at 0.5)
_ABS_TICK_TARGETS = (0.62, 0.74, 0.86, 0.95)


def _abs_tick_exponents(base: float) -> list[int]:
    """Exponents k from the sequence 1, 2, 3, 5, 10, 20, 30, 50, 100, ... such that
    base**k is close to the target positions on the abs colorbar."""
    nice = [m * 10**e for e in range(7) for m in (1, 2, 3, 5)]
    pos = scale_log_abs(np.array(nice) * np.log(base))
    ks = {nice[int(np.argmin(np.abs(pos - t)))] for t in _ABS_TICK_TARGETS}
    return sorted(ks)


def _power_label(base: float, k: int) -> str:
    """base**k for the colorbar: plain numbers (or fractions) for small integer
    powers, e.g., 8, 1/8, 10, and exponent notation otherwise, e.g., 2^{10}."""
    if k == 0:
        return "$1$"
    if float(base).is_integer() and base ** abs(k) < 100:
        n = int(base) ** abs(k)
        return f"${n}$" if k > 0 else f"$\\frac{{1}}{{{n}}}$"
    m = np.log10(base)
    if m >= 1 and m.is_integer():
        # powers of 10, e.g., base 1e10
        return f"$10^{{{int(m) * k}}}$"
    if abs(k) == 1:
        return f"${base:g}$" if k > 0 else f"$\\frac{{1}}{{{base:g}}}$"
    return f"${base:g}^{{{k}}}$"


_Range = tuple[float, float, int]


class Plotter:
    """Plot several (precomputed) functions on the same grid, e.g., for animations.

    The grid points are available as Plotter.Z.
    """

    def __init__(self, x_range: _Range, y_range: _Range):
        self.Z = _get_z_grid_for_image(x_range, y_range)
        self.extent = (x_range[0], x_range[1], y_range[0], y_range[1])

    def plot(
        self,
        fz: np.ndarray,
        *,
        num_arg_steps: int = 0,
        abs_step_factor: float = 0,
        add_colorbars: bool | tuple[bool, bool] = True,
        colorbar_pad: tuple[float, float] = (0.2, 0.5),
        add_axes_labels: bool = True,
        saturation_adjustment: float = 1.28,
    ):
        """Plot the function values fz at the points self.Z.

        fz: Function values, same shape as self.Z (or broadcastable to it).
        num_arg_steps: Quantize the argument: number of hues per full turn, with edges at
            arg = k * 2 * pi / num_arg_steps. 0 (default): no quantization.
        abs_step_factor: Quantize the absolute value: a new lightness step each time |f|
            grows by this factor, i.e., edges at |f| = abs_step_factor**k. 0 (default):
            no quantization.
        add_colorbars: Add the abs and arg colorbars; a bool or a pair (abs, arg).
        colorbar_pad: Padding of the abs and arg colorbars.
        add_axes_labels: Label the axes Re(z) and Im(z).
        saturation_adjustment: Chroma of the colors; 0 gives a grey image.
        """
        return _plot(
            self.Z,
            np.broadcast_to(np.asarray(fz), self.Z.shape),
            self.extent,
            num_arg_steps=num_arg_steps,
            abs_step_factor=abs_step_factor,
            add_colorbars=add_colorbars,
            colorbar_pad=colorbar_pad,
            add_axes_labels=add_axes_labels,
            saturation_adjustment=saturation_adjustment,
        )


def _evaluate(f: Callable[[np.ndarray], np.ndarray], Z: np.ndarray) -> np.ndarray:
    # always pass a flat vector, makes it easier for f(); broadcast so that functions
    # returning a scalar (constants) work, too
    fz = np.asarray(f(Z.ravel()))
    return np.broadcast_to(fz, (Z.size,)).reshape(Z.shape)


def plot(
    f: Callable[[np.ndarray], np.ndarray],
    x_range: _Range,
    y_range: _Range,
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool | tuple[bool, bool] = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_labels: bool = True,
    saturation_adjustment: float = 1.28,
):
    """Domain coloring plot of f: hue shows arg f, lightness shows |f|.

    f: Function to plot; gets a 1D array of complex values.
    x_range, y_range: (min, max, number of pixels) of the real and imaginary part.
    num_arg_steps: Quantize the argument: number of hues per full turn, with edges at
        arg = k * 2 * pi / num_arg_steps. 0 (default): no quantization.
    abs_step_factor: Quantize the absolute value: a new lightness step each time |f|
        grows by this factor, i.e., edges at |f| = abs_step_factor**k. 0 (default):
        no quantization.
    add_colorbars: Add the abs and arg colorbars; a bool or a pair (abs, arg).
    colorbar_pad: Padding of the abs and arg colorbars.
    add_axes_labels: Label the axes Re(z) and Im(z).
    saturation_adjustment: Chroma of the colors; 0 gives a grey image.
    """
    Z = _get_z_grid_for_image(x_range, y_range)
    return _plot(
        Z,
        _evaluate(f, Z),
        (x_range[0], x_range[1], y_range[0], y_range[1]),
        num_arg_steps=num_arg_steps,
        abs_step_factor=abs_step_factor,
        add_colorbars=add_colorbars,
        colorbar_pad=colorbar_pad,
        add_axes_labels=add_axes_labels,
        saturation_adjustment=saturation_adjustment,
    )


def _plot(
    Z: np.ndarray,
    fz: np.ndarray,
    extent: tuple[float, float, float, float],
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool | tuple[bool, bool] = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_labels: bool = True,
    saturation_adjustment: float = 1.28,
):
    assert Z.shape == fz.shape
    _check(num_arg_steps, abs_step_factor)

    _plot_colors(
        quantize(fz, num_arg_steps=num_arg_steps, abs_step_factor=abs_step_factor),
        extent,
        saturation_adjustment=saturation_adjustment,
    )

    if add_axes_labels:
        plt.xlabel("Re(z)")
        # ylabel off-center, <https://github.com/matplotlib/matplotlib/issues/21467>
        plt.ylabel(
            "Im(z)",
            rotation="horizontal",
            loc="center",
            verticalalignment="center",
            labelpad=10,
        )

    if isinstance(add_colorbars, bool):
        add_colorbars = (add_colorbars, add_colorbars)

    divider = make_axes_locatable(plt.gca())

    if add_colorbars[0]:
        cax = divider.append_axes("right", size="5%", pad=colorbar_pad[0])
        _add_colorbar_abs(cax, abs_step_factor)

    if add_colorbars[1]:
        # if it's the only colorbar, it gets the first pad
        pad = colorbar_pad[1] if add_colorbars[0] else colorbar_pad[0]
        cax = divider.append_axes("right", size="5%", pad=pad)
        _add_colorbar_arg(cax, saturation_adjustment, num_arg_steps)
    return plt
