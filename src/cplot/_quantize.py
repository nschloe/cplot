"""Quantization of |f| and arg f before the color mapping.

The colors become piecewise constant and the level sets
|f| = abs_step_factor^k and arg f = k 2pi / num_arg_steps show up as the edges between
flat regions:

  * abs: a new step every factor abs_step_factor in |f|; each band [b^k, b^(k+1)]
    gets the color of its (logarithmic) center b^(k+1/2),
  * arg: num_arg_steps sectors per full turn, each with the color of its center
    angle; the edges sit at arg = k 2pi / num_arg_steps, so for multiples of 4, they
    include 0, +-pi/2, and pi.

The input is a 2D array of function values on the pixel grid. The steps are
antialiased over one pixel with the screen-space gradient (finite differences
between neighboring pixels). Where the steps would get narrower than a few pixels,
e.g., close to zeros, poles, and essential singularities, the quantization fades out
to the smooth coloring.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

# Quantization is fully applied where a step is wider than 1 / _FADE[0] pixels and
# fully off where it is narrower than 1 / _FADE[1] pixels.
_FADE = (0.15, 0.45)

# Lower bound for the gradient (in steps per pixel) in the antialiasing. Functions that
# are constant on a step edge up to round-off, e.g., |z / abs(z)| = 1, have gradients of
# the size of the round-off; without the bound, it'd be blown up to full steps.
_MIN_GRADIENT = 1.0e-6


def _max_abs_neighbor_diff(d: np.ndarray, axis: int) -> np.ndarray:
    # differences between neighbors along axis, assigned to both adjacent pixels
    # (the larger one wins), so that the array keeps its shape
    d = np.abs(d)
    pad_lo = [(0, 0)] * d.ndim
    pad_hi = [(0, 0)] * d.ndim
    pad_lo[axis] = (1, 0)
    pad_hi[axis] = (0, 1)
    return np.maximum(np.pad(d, pad_lo, mode="edge"), np.pad(d, pad_hi, mode="edge"))


def _grad_mag(diffs: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    """Screen-space gradient magnitude (units per pixel) from per-axis differences;
    non-finite -> inf (no quantization there)."""
    sq = np.zeros(shape)
    for axis, d in enumerate(diffs):
        if d is not None:
            sq += _max_abs_neighbor_diff(d, axis) ** 2
    return np.nan_to_num(np.sqrt(sq), nan=np.inf)


def _axis_diffs(fun, a: np.ndarray) -> list[np.ndarray | None]:
    return [
        fun(np.moveaxis(a, axis, 0)).swapaxes(0, axis) if a.shape[axis] > 1 else None
        for axis in range(a.ndim)
    ]


def _fade(dx: np.ndarray) -> np.ndarray:
    """1 where steps are wide, 0 where they would be narrower than a few pixels."""
    lo, hi = _FADE
    with np.errstate(divide="ignore"):
        t = (np.log(dx) - np.log(lo)) / (np.log(hi) - np.log(lo))
    t = np.clip(t, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _soft_stair(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """x in (n, n + 1) -> n + 1/2; the step at integer n is linear over one pixel,
    and it fades out where the steps get too narrow."""
    dx = np.maximum(dx, _MIN_GRADIENT)
    n = np.round(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        stair = n + np.clip((x - n) / dx, -0.5, 0.5)
        out = x + (stair - x) * _fade(dx)
    # non-finite input (0, inf, nan)
    return np.where(np.isfinite(out), out, x)


def quantize(
    fz: ArrayLike, num_arg_steps: int = 0, abs_step_factor: float = 0
) -> np.ndarray:
    """Quantize the 2D array fz in arg and/or abs direction (0: not at all)."""
    fz = np.asarray(fz)
    _check(num_arg_steps, abs_step_factor)
    if fz.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {fz.shape}.")
    if not num_arg_steps and not abs_step_factor:
        return fz
    du, dv = _gradients(fz, num_arg_steps, abs_step_factor)
    return _quantize_values(fz, du, dv, num_arg_steps, abs_step_factor)


def _gradients(
    fz: np.ndarray, num_arg_steps: int, abs_step_factor: float
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Screen-space gradients (steps per pixel) of the abs and arg step functions on
    the 2D pixel grid fz; None where that quantization is off."""
    du = dv = None
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if abs_step_factor:
            u = np.log(np.abs(fz)) / np.log(abs_step_factor)
            du = _grad_mag(_axis_diffs(lambda a: np.diff(a, axis=0), u), u.shape)
        if num_arg_steps:
            # angle differences via quotients: no jumps at the branch cut
            dv = (
                num_arg_steps
                / (2 * np.pi)
                * _grad_mag(
                    _axis_diffs(lambda a: np.angle(a[1:] / a[:-1]), fz), fz.shape
                )
            )
    return du, dv


def _quantize_values(
    fz: np.ndarray,
    du: np.ndarray | None,
    dv: np.ndarray | None,
    num_arg_steps: int,
    abs_step_factor: float,
) -> np.ndarray:
    """Quantize the values fz (any shape), given the gradients du, dv (broadcastable
    to fz) of the pixels they belong to."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        absval = np.abs(fz)
        angle = np.angle(fz)

        if abs_step_factor:
            u = np.log(absval) / np.log(abs_step_factor)
            absval = abs_step_factor ** _soft_stair(u, du)

        if num_arg_steps:
            scale = num_arg_steps / (2 * np.pi)
            angle = _soft_stair(angle * scale, dv) / scale

        out = absval * np.exp(1j * angle)

    # keep exact zeros, infinities, nans as they are
    return np.where(np.isfinite(out), out, fz)


def _check(num_arg_steps: int, abs_step_factor: float) -> None:
    if num_arg_steps != int(num_arg_steps) or num_arg_steps < 0:
        raise ValueError(
            f"num_arg_steps must be a nonnegative integer, got {num_arg_steps}."
        )
    if abs_step_factor != 0 and not abs_step_factor > 1:
        raise ValueError(
            f"abs_step_factor must be 0 (off) or larger than 1, got {abs_step_factor}."
        )
