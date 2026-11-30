from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ._colors import get_srgb1, scale_abs, scale_abs_inv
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
    abs_scaling: Callable[[np.ndarray], np.ndarray] | None = None,
    saturation_adjustment: float = 1.28,
):
    rgb_vals = get_srgb1(
        fz,
        abs_scaling=abs_scaling,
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

    # ticks at the step edges, or at powers of 2 without quantization
    base = abs_step_factor if abs_step_factor else 2
    a = f"{base:g}"
    scaled_vals = scale_abs(np.array([base**k for k in range(-3, 4)], dtype=float))
    cb0.set_ticks([0.0, *scaled_vals, 1.0])
    if float(base).is_integer() and base < 4:
        b = int(base)
        cb0.set_ticklabels(
            [
                "0",
                f"$\\frac{{1}}{{{b**3}}}$",
                f"$\\frac{{1}}{{{b**2}}}$",
                f"$\\frac{{1}}{{{b}}}$",
                "$1$",
                f"{b}",
                f"{b**2}",
                f"{b**3}",
                "$\\infty$",
            ]
        )
    else:
        cb0.set_ticklabels(
            [
                "$0$",
                f"${a}^{{-3}}$",
                f"${a}^{{-2}}$",
                f"${a}^{{-1}}$",
                "$1$",
                f"${a}^1$",
                f"${a}^2$",
                f"${a}^3$",
                "$\\infty$",
            ]
        )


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


def _flat_lightness(r: np.ndarray) -> np.ndarray:
    # constant lightness, used for plot_arg()
    return np.full_like(r, 0.5, dtype=float)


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
    # constant lightness, for plot_arg()
    flat_lightness: bool = False,
):
    assert Z.shape == fz.shape
    _check(num_arg_steps, abs_step_factor)

    _plot_colors(
        quantize(fz, num_arg_steps=num_arg_steps, abs_step_factor=abs_step_factor),
        extent,
        _flat_lightness if flat_lightness else None,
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
        # if it's the only colorbar, it's the first one
        pad = colorbar_pad[1] if add_colorbars[0] else colorbar_pad[0]
        cax = divider.append_axes("right", size="5%", pad=pad)
        _add_colorbar_arg(cax, saturation_adjustment, num_arg_steps)
    return plt


def plot_abs(
    f: Callable[[np.ndarray], np.ndarray],
    x_range: _Range,
    y_range: _Range,
    *,
    abs_step_factor: float = 0,
    add_colorbars: bool = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_labels: bool = True,
):
    """Plot only the absolute value of f (grey lightness), like plot()."""
    Z = _get_z_grid_for_image(x_range, y_range)
    return _plot(
        Z,
        _evaluate(f, Z),
        (x_range[0], x_range[1], y_range[0], y_range[1]),
        abs_step_factor=abs_step_factor,
        add_colorbars=(add_colorbars, False),
        colorbar_pad=colorbar_pad,
        add_axes_labels=add_axes_labels,
        saturation_adjustment=0.0,
    )


def plot_arg(
    f: Callable[[np.ndarray], np.ndarray],
    x_range: _Range,
    y_range: _Range,
    *,
    num_arg_steps: int = 0,
    add_colorbars: bool = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_labels: bool = True,
    saturation_adjustment: float = 1.28,
):
    """Plot only the argument of f (phase portrait, constant lightness), like plot()."""
    Z = _get_z_grid_for_image(x_range, y_range)
    return _plot(
        Z,
        _evaluate(f, Z),
        (x_range[0], x_range[1], y_range[0], y_range[1]),
        num_arg_steps=num_arg_steps,
        add_colorbars=(False, add_colorbars),
        colorbar_pad=colorbar_pad,
        add_axes_labels=add_axes_labels,
        saturation_adjustment=saturation_adjustment,
        flat_lightness=True,
    )


# "Phase plot" is a common name for this kind of plots
plot_phase = plot_arg
