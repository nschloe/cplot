from __future__ import annotations

import warnings
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import RendererBase
from matplotlib.font_manager import FontProperties
from matplotlib.image import AxesImage
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter, Locator
from mpl_toolkits.axes_grid1 import axes_size, make_axes_locatable

from ._colors import get_srgb1, scale_abs_inv
from ._quantize import _check, _gradients, _quantize_values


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


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def _rgba(
    fz: np.ndarray,
    du: np.ndarray | None,
    dv: np.ndarray | None,
    num_arg_steps: int,
    abs_step_factor: float,
    saturation_adjustment: float,
) -> np.ndarray:
    """Colors of the values fz (any shape) as RGBA; nan is transparent (white would
    look like a pole)."""
    if num_arg_steps or abs_step_factor:
        fz = _quantize_values(fz, du, dv, num_arg_steps, abs_step_factor)
    rgb = get_srgb1(fz, saturation_adjustment=saturation_adjustment)
    is_nan = np.any(np.isnan(rgb), axis=-1)
    rgba = np.empty((*rgb.shape[:-1], 4))
    rgba[..., :3] = np.where(is_nan[..., None], 0.0, rgb)
    rgba[..., 3] = np.where(is_nan, 0.0, 1.0)
    return rgba


# Adaptive supersampling: a pixel is refined if any of its color channels differs from
# that of a horizontal or vertical neighbor by more than this (in sRGB, in [0, 1]).
_SUPERSAMPLING_THRESHOLD = 0.08


def _needs_refinement(rgba: np.ndarray) -> np.ndarray:
    mask = np.zeros(rgba.shape[:2], dtype=bool)
    for axis in (0, 1):
        if rgba.shape[axis] < 2:
            continue
        a = rgba[:-1] if axis == 0 else rgba[:, :-1]
        b = rgba[1:] if axis == 0 else rgba[:, 1:]
        # transparent pixels have meaningless color: compare alpha only there
        both = (a[..., 3] > 0) & (b[..., 3] > 0)
        diff = np.abs(a[..., 3] - b[..., 3]) > 0
        diff |= both & np.any(
            np.abs(a[..., :3] - b[..., :3]) > _SUPERSAMPLING_THRESHOLD, axis=-1
        )
        if axis == 0:
            mask[:-1] |= diff
            mask[1:] |= diff
        else:
            mask[:, :-1] |= diff
            mask[:, 1:] |= diff
    return mask


def _supersample(
    f: Callable[[np.ndarray], np.ndarray],
    Z: np.ndarray,
    pixel_size: tuple[float, float],
    rgba: np.ndarray,
    rgba_detect: np.ndarray,
    du: np.ndarray | None,
    dv: np.ndarray | None,
    k: int,
    num_arg_steps: int,
    abs_step_factor: float,
    saturation_adjustment: float,
) -> np.ndarray:
    """Recompute the pixels whose color differs strongly from a neighbor's as the
    average of k x k samples in the pixel, in linear light.

    rgba_detect: the colors to look for strong differences in. Without quantization,
    that's rgba; with quantization, the unquantized colors (the quantization edges are
    antialiased already and don't need refinement).
    """
    idx = np.nonzero(_needs_refinement(rgba_detect))
    if len(idx[0]) == 0:
        return rgba
    t = (np.arange(k) + 0.5) / k - 0.5
    ox, oy = np.meshgrid(t * pixel_size[0], t * pixel_size[1])
    zs = Z[idx][:, None] + (ox + 1j * oy).ravel()[None, :]
    rgba_s = _rgba(
        _evaluate(f, zs),
        None if du is None else du[idx][:, None],
        None if dv is None else dv[idx][:, None],
        num_arg_steps,
        abs_step_factor,
        saturation_adjustment,
    )
    # average in linear light, weighted with alpha (premultiplied)
    alpha = rgba_s[..., 3]
    lin = np.sum(_srgb_to_linear(rgba_s[..., :3]) * alpha[..., None], axis=1)
    alpha_mean = np.mean(alpha, axis=1)
    with np.errstate(invalid="ignore"):
        lin /= np.sum(alpha, axis=1)[:, None]
    rgba = rgba.copy()
    rgba[idx] = np.column_stack(
        [np.where(alpha_mean[:, None] > 0, _linear_to_srgb(lin), 0.0), alpha_mean]
    )
    return rgba


# width of the colorbar, relative to the height of the plot
_COLORBAR_ASPECT = 1.6 / 20
# gap (in points) between the top of the colorbar and the baseline of its arg label;
# leaves room for the pi tick label, which sticks out above the bar
_ARG_LABEL_PAD = 7.0


def _colorbar_function(z: np.ndarray) -> np.ndarray:
    """The colorbar is a plot of this function on [0, 1] x [-pi, pi]: the real part
    is the scaled abs value s in [0, 1] (0 to infinity), the imaginary part the arg."""
    # snapping to device pixels may put the outermost pixel centers slightly outside
    s = np.clip(z.real, 0.0, 1.0)
    with np.errstate(divide="ignore", over="ignore"):
        return scale_abs_inv(s) * np.exp(1j * z.imag)


_ABS_TICK_LABELS = {0.0: "$0$", 0.5: "$1$", 1.0: "$\\infty$"}


class _AbsTickLocator(Locator):
    """Ticks 0, 1, infinity of the abs axis of the colorbar. The 1 is left out when
    the bar is too narrow for all three labels, e.g., for short plots. Decided when the
    axis is drawn, so it adapts to the figure size."""

    # minimum gap between two labels, in units of the font size
    gap = 0.3

    def __call__(self):
        return [0.0, 0.5, 1.0] if self._room_for_one() else [0.0, 1.0]

    def _room_for_one(self) -> bool:
        # the tick labels' font (not via the ticks: they ask this locator)
        prop = FontProperties(size=plt.rcParams["xtick.labelsize"])
        w0, w1, winf = (
            TextPath((0, 0), _ABS_TICK_LABELS[v], prop=prop).get_extents().width
            for v in (0.0, 0.5, 1.0)
        )
        # half the bar (from one tick to the next), in points
        half = self.axis.axes.bbox.width / self.axis.figure.dpi * 72 / 2
        need = max(w0, winf) / 2 + w1 / 2 + self.gap * prop.get_size_in_points()
        return half >= need


def _add_colorbar(
    cax,
    num_arg_steps: int,
    abs_step_factor: float,
    saturation_adjustment: float,
):
    """One bar for both abs and arg: arg runs up, abs runs across. Like the plot, it is
    rendered at draw time on the device pixel grid and quantized the same way."""

    def render(xspec, yspec):
        return _image(
            _colorbar_function,
            xspec,
            yspec,
            num_arg_steps,
            abs_step_factor,
            saturation_adjustment,
            1,
        )

    extent = (0.0, 1.0, -np.pi, np.pi)
    im = _FunctionImage(cax, render, extent)
    im.set_clip_path(cax.patch)
    cax.add_image(im)
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(-np.pi, np.pi)
    cax.set_aspect("auto")

    cax.xaxis.set_major_locator(_AbsTickLocator())
    cax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: _ABS_TICK_LABELS.get(float(x), ""))
    )
    cax.set_xlabel("abs")

    if saturation_adjustment == 0.0:
        # grey image: arg is invisible
        cax.set_yticks([])
        return

    cax.yaxis.tick_right()
    cax.set_yticks(
        [-np.pi, -np.pi / 2, 0, +np.pi / 2, np.pi],
        [r"$-\pi$", r"$-\dfrac{\pi}{2}$", "$0$", r"$\dfrac{\pi}{2}$", r"$\pi$"],
    )
    _center_fraction_labels(cax)
    # The arg label goes on top, right-aligned with the widest tick label. That way,
    # it sits above its ticks without making the figure any wider. Offset in points,
    # so it stays in place for any dpi.
    cax.annotate(
        "arg",
        (1.0, 1.0),
        xycoords="axes fraction",
        xytext=(_tick_label_overhang(cax) * 72, _ARG_LABEL_PAD),
        textcoords="offset points",
        ha="right",
        va="baseline",
        fontsize=cax.xaxis.label.get_fontsize(),
    )


def _center_fraction_labels(cax):
    """Put the fraction bar of fraction tick labels on the tick.

    The default va="center_baseline" puts the tick halfway between the top of the
    label and its baseline. For a fraction, the baseline lies below the bar (and the
    denominator hangs below the baseline), so the bar would sit below the tick.
    Centering the whole box, numerator and denominator alike, puts the bar on it.
    """
    for label in cax.get_yticklabels():
        if "frac" in label.get_text():
            label.set_verticalalignment("center")


def _tick_label_overhang(cax) -> float:
    """How far (in inches) the y tick marks and labels of cax stick out of it."""
    renderer = cax.figure.canvas.get_renderer()
    widths = [
        (t.get_tick_padding() + t.get_pad()) / 72
        + label.get_window_extent(renderer).width / cax.figure.dpi
        for t in cax.yaxis.get_major_ticks()
        for label in (t.label1, t.label2)
        if label.get_visible() and label.get_text()
    ]
    return max(widths, default=0.0)


_FixedRange = tuple[float, float, int]
_Range = tuple[float, float] | _FixedRange


class Plotter:
    """Plot several (precomputed) functions on the same grid, e.g., for animations.

    The grid points are available as Plotter.Z.
    """

    def __init__(self, x_range: _FixedRange, y_range: _FixedRange):
        self.Z = _get_z_grid_for_image(x_range, y_range)
        self.extent = (x_range[0], x_range[1], y_range[0], y_range[1])

    def plot(
        self,
        fz: np.ndarray,
        *,
        num_arg_steps: int = 0,
        abs_step_factor: float = 0,
        add_colorbars: bool = True,
        colorbar_pad: float = 0.2,
        add_axes_labels: bool = True,
        saturation_adjustment: float = 1.28,
    ):
        """Plot the function values fz at the points self.Z.

        fz: Function values, same shape as self.Z (or broadcastable to it).
        num_arg_steps: Quantize the argument: number of hues per full turn, with edges at
            arg = k * 2 * pi / num_arg_steps. 8 is a good choice. 0 (default): no
            quantization.
        abs_step_factor: Quantize the absolute value: a new lightness step each time |f|
            grows by this factor, i.e., edges at |f| = abs_step_factor**k. 0 (default):
            no quantization.
        add_colorbars: Add the colorbar (arg up, abs across).
        colorbar_pad: Gap (in inches) between the plot and the colorbar.
        add_axes_labels: Label the axes Re and Im.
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


class _FunctionImage(AxesImage):
    """Image of a function, rendered at draw time on exactly the output pixel grid.

    matplotlib would otherwise resample a precomputed image to the size it gets on
    the canvas, which blurs it and, since it interpolates gamma-encoded sRGB values,
    also shifts the luminance of fine features. Here, the visible part of the
    function's extent is snapped to whole device pixels and rendered at exactly that
    resolution, so the resampling is the identity. This adapts to the figure size,
    savefig(dpi=...), and zooming.
    """

    def __init__(self, ax, render: Callable, extent, **kwargs):
        super().__init__(ax, origin="lower", interpolation="nearest", **kwargs)
        self._render = render
        self._render_key = None
        # placeholder until the first draw (draw() skips images without data)
        self.set_data(np.zeros((1, 1, 4)))
        self.set_extent(extent)

    def make_image(self, renderer, magnification=1.0, unsampled=False):
        if getattr(renderer.draw_image, "__wrapped__", None) is RendererBase.draw_image:
            # layout-only draw (e.g., for savefig(bbox_inches="tight")): matplotlib's
            # RendererBase._draw_disabled() has replaced the draw methods by no-op
            # wrappers; don't evaluate f for nothing
            return None, 0, 0, None
        x0, x1, y0, y1 = self.get_extent()
        # visible part
        (vx0, vx1), (vy0, vy1) = (
            sorted(self.axes.get_xlim()),
            sorted(self.axes.get_ylim()),
        )
        x0, x1, y0, y1 = max(x0, vx0), min(x1, vx1), max(y0, vy0), min(y1, vy1)
        if x0 >= x1 or y0 >= y1:
            return None, 0, 0, None
        # snap to whole device pixels
        trans = self.get_transform()
        corners = trans.transform([(x0, y0), (x1, y1)]) * magnification
        # inverted axes: render in increasing data coordinates, flip the result
        flip_x, flip_y = corners[0] > corners[1]
        (px0, py0), (px1, py1) = np.sort(corners, axis=0)
        px0, py0 = np.floor(px0 + 1e-6), np.floor(py0 + 1e-6)
        px1, py1 = np.ceil(px1 - 1e-6), np.ceil(py1 - 1e-6)
        nx, ny = int(px1 - px0), int(py1 - py0)
        if nx < 1 or ny < 1:
            return None, 0, 0, None
        (x0, y0), (x1, y1) = np.sort(
            trans.inverted().transform(
                np.array([(px0, py0), (px1, py1)]) / magnification
            ),
            axis=0,
        )
        key = (x0, x1, y0, y1, nx, ny)
        if key != self._render_key:
            self.set_data(self._render((x0, x1, nx), (y0, y1, ny)))
            self._render_key = key
        out = self.to_rgba(self._A, bytes=True, norm=False)
        alpha = self._get_scalar_alpha()
        if alpha != 1.0:
            out = out.copy()  # to_rgba may return its input for uint8 data
            out[..., 3] = (out[..., 3] * alpha).astype(np.uint8)
        if flip_x:
            out = out[:, ::-1]
        if flip_y:
            out = out[::-1]
        # The renderer needs a contiguous array.
        out = np.ascontiguousarray(out)
        # The data is on the device pixel grid already. The renderer clips it to the
        # Axes (see plot()). The unsampled path (for vector backends) is only taken
        # with interpolation="none", never here.
        return out, px0 / magnification, py0 / magnification, None


def _check_supersampling(supersampling: int) -> None:
    if supersampling != int(supersampling) or supersampling < 1:
        raise ValueError(
            f"supersampling must be a positive integer, got {supersampling}."
        )


def _check_extent(x_range, y_range) -> tuple[float, float, float, float]:
    extent = (x_range[0], x_range[1], y_range[0], y_range[1])
    if not (extent[0] < extent[1] and extent[2] < extent[3]):
        raise ValueError(f"Expected min < max, got {x_range} and {y_range}.")
    return extent


def _image(
    f, xspec, yspec, num_arg_steps, abs_step_factor, saturation_adjustment, k
) -> np.ndarray:
    """RGBA image of f on the pixel grid, bottom row (Im = ymin) first."""
    Z = _get_z_grid_for_image(xspec, yspec)
    return _render(
        Z,
        _evaluate(f, Z),
        (xspec[1] - xspec[0]) / xspec[2],
        (yspec[1] - yspec[0]) / yspec[2],
        num_arg_steps,
        abs_step_factor,
        saturation_adjustment,
        f=f,
        supersampling=k,
    )


def plot(
    f: Callable[[np.ndarray], np.ndarray],
    x_range: _Range,
    y_range: _Range,
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool = True,
    colorbar_pad: float = 0.2,
    add_axes_labels: bool = True,
    saturation_adjustment: float = 1.28,
    supersampling: int = 4,
):
    """Domain coloring plot of f: hue shows arg f, lightness shows |f|.

    f: Function to plot; gets a 1D array of complex values.
    x_range, y_range: (min, max) of the real and imaginary part. f is evaluated when
        the figure is drawn, at exactly one point per output pixel (for the actual
        figure size and dpi, also in savefig), so the image is never resampled. The
        resolution is hence set via the figure size and dpi. (min, max, number of
        pixels) is deprecated.
    num_arg_steps: Quantize the argument: number of hues per full turn, with edges at
        arg = k * 2 * pi / num_arg_steps. 8 is a good choice. 0 (default): no
        quantization.
    abs_step_factor: Quantize the absolute value: a new lightness step each time |f|
        grows by this factor, i.e., edges at |f| = abs_step_factor**k. 0 (default):
        no quantization.
    add_colorbars: Add the colorbar (arg up, abs across).
    colorbar_pad: Gap (in inches) between the plot and the colorbar.
    add_axes_labels: Label the axes Re and Im.
    saturation_adjustment: Chroma of the colors; 0 gives a grey image.
    supersampling: Adaptive supersampling against aliasing, e.g., close to essential
        singularities: pixels whose color differs strongly from a neighbor's are
        recomputed as the average (in linear light) of supersampling x supersampling
        evaluations of f in the pixel. 1: off.
    """
    _check_supersampling(supersampling)
    _check(num_arg_steps, abs_step_factor)
    if len(x_range) != len(y_range) or len(x_range) not in (2, 3):
        raise ValueError(
            f"x_range and y_range must both be (min, max), got {x_range} and {y_range}."
        )
    extent = _check_extent(x_range, y_range)
    if len(x_range) == 3:
        warnings.warn(
            "The number of pixels in x_range and y_range of cplot.plot() is deprecated. "
            "Use (min, max): f is then evaluated at the resolution the plot has on the "
            "canvas; set it via the figure size and dpi.",
            DeprecationWarning,
            stacklevel=2,
        )

    def render(xspec, yspec):
        return _image(
            f,
            xspec,
            yspec,
            num_arg_steps,
            abs_step_factor,
            saturation_adjustment,
            int(supersampling),
        )

    ax = plt.gca()
    if len(x_range) == 3:
        _imshow(ax, render(x_range, y_range), extent)
    else:
        im = _FunctionImage(ax, render, extent)
        # clip to the Axes like imshow does; add_image doesn't
        im.set_clip_path(ax.patch)
        ax.add_image(im)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")

    return _decorate(
        ax,
        num_arg_steps=num_arg_steps,
        abs_step_factor=abs_step_factor,
        add_colorbars=add_colorbars,
        colorbar_pad=colorbar_pad,
        add_axes_labels=add_axes_labels,
        saturation_adjustment=saturation_adjustment,
    )


def _render(
    Z: np.ndarray,
    fz: np.ndarray,
    hx: float,
    hy: float,
    num_arg_steps: int,
    abs_step_factor: float,
    saturation_adjustment: float,
    f: Callable[[np.ndarray], np.ndarray] | None = None,
    supersampling: int = 1,
) -> np.ndarray:
    """RGBA image of the values fz on the pixel grid Z (pixel size hx x hy)."""
    du, dv = _gradients(fz, num_arg_steps, abs_step_factor)
    rgba = _rgba(fz, du, dv, num_arg_steps, abs_step_factor, saturation_adjustment)
    if f is None or supersampling == 1:
        return rgba
    quantized = bool(num_arg_steps or abs_step_factor)
    return _supersample(
        f,
        Z,
        (hx, hy),
        rgba,
        _rgba(fz, None, None, 0, 0, saturation_adjustment) if quantized else rgba,
        du,
        dv,
        supersampling,
        num_arg_steps,
        abs_step_factor,
        saturation_adjustment,
    )


def _imshow(ax, rgba: np.ndarray, extent: tuple[float, float, float, float]) -> None:
    """Show a precomputed (fixed-resolution) image, bottom row first."""
    ax.imshow(
        rgba,
        extent=extent,
        # Don't use "nearest" interpolation, it creates color blocking artifacts:
        # <https://github.com/matplotlib/matplotlib/issues/21499>
        origin="lower",
        aspect="equal",
    )


def _plot(
    Z: np.ndarray,
    fz: np.ndarray,
    extent: tuple[float, float, float, float],
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool = True,
    colorbar_pad: float = 0.2,
    add_axes_labels: bool = True,
    saturation_adjustment: float = 1.28,
):
    """Plot precomputed values fz on the grid Z (fixed resolution)."""
    assert Z.shape == fz.shape
    _check(num_arg_steps, abs_step_factor)
    ny, nx = Z.shape
    ax = plt.gca()
    _imshow(
        ax,
        _render(
            Z,
            fz,
            (extent[1] - extent[0]) / nx,
            (extent[3] - extent[2]) / ny,
            num_arg_steps,
            abs_step_factor,
            saturation_adjustment,
        ),
        extent,
    )
    return _decorate(
        ax,
        num_arg_steps=num_arg_steps,
        abs_step_factor=abs_step_factor,
        add_colorbars=add_colorbars,
        colorbar_pad=colorbar_pad,
        add_axes_labels=add_axes_labels,
        saturation_adjustment=saturation_adjustment,
    )


def _decorate(
    ax,
    *,
    num_arg_steps: int,
    abs_step_factor: float,
    add_colorbars: bool,
    colorbar_pad: float,
    add_axes_labels: bool,
    saturation_adjustment: float,
):
    if add_axes_labels:
        ax.set_xlabel("Re")
        # ylabel off-center, <https://github.com/matplotlib/matplotlib/issues/21467>
        ax.set_ylabel(
            "Im",
            rotation="horizontal",
            loc="center",
            verticalalignment="center",
            labelpad=10,
        )

    if not isinstance(add_colorbars, bool):
        warnings.warn(
            "add_colorbars as a pair (abs, arg) is deprecated: there is only one "
            "colorbar for both now. Pass a bool.",
            DeprecationWarning,
            stacklevel=3,
        )
        add_colorbars = any(add_colorbars)
    if not np.isscalar(colorbar_pad):
        warnings.warn(
            "colorbar_pad as a pair is deprecated: there is only one colorbar now. "
            "Pass the gap between the plot and the colorbar (in inches).",
            DeprecationWarning,
            stacklevel=3,
        )
        colorbar_pad = colorbar_pad[0]

    if add_colorbars:
        divider = make_axes_locatable(ax)
        # The colorbar runs along the full height of the plot; make its width a fixed
        # fraction of that height (not of the plot's width, which would make it thin
        # for tall plots and fat for wide ones).
        cax = divider.append_axes(
            "right",
            size=axes_size.AxesY(ax, aspect=_COLORBAR_ASPECT),
            pad=colorbar_pad,
        )
        _add_colorbar(cax, num_arg_steps, abs_step_factor, saturation_adjustment)
        # append_axes() makes cax the current Axes; plt.title() etc. are for the plot
        plt.sca(ax)
    return plt
