from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation
from numpy.typing import ArrayLike

from ._colors import get_srgb1


def tripcolor(triang, fz: ArrayLike):
    fz = np.asarray(fz)
    rgb = get_srgb1(fz)

    # Leave out the triangles with a nan vertex, there is no color to interpolate.
    is_nan = np.any(np.isnan(rgb), axis=-1)
    if np.any(is_nan):
        mask = np.any(is_nan[triang.triangles], axis=1)
        if triang.mask is not None:
            mask |= triang.mask
        # don't modify the user's triangulation
        triang = Triangulation(triang.x, triang.y, triang.triangles, mask)
        rgb = np.where(is_nan[:, None], 0.0, rgb)

    # https://github.com/matplotlib/matplotlib/issues/10265#issuecomment-358684592
    n = fz.shape[0]
    z2 = np.arange(n)
    cmap = mpl.colors.ListedColormap(rgb)
    plt.tripcolor(triang, z2, shading="gouraud", cmap=cmap)
    return plt
