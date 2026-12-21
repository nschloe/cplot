import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np

import cplot


def test_tripcolor():
    # Adapted from
    # <https://matplotlib.org/gallery/images_contours_and_fields/tripcolor_demo.html#sphx-glr-gallery-images-contours-and-fields-tripcolor-demo-py>
    # First create the x and y coordinates of the points.
    n_angles = 36
    n_radii = 8
    min_radius = 0.25
    radii = np.linspace(min_radius, 0.95, n_radii)

    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    angles = np.repeat(angles[..., np.newaxis], n_radii, axis=1)
    angles[:, 1::2] += np.pi / n_angles

    x = (radii * np.cos(angles)).flatten()
    y = (radii * np.sin(angles)).flatten()
    z = 2 * (x + 1j * y)

    # Create the Triangulation; no triangles so Delaunay triangulation created.
    triang = tri.Triangulation(x, y)

    # Mask off unwanted triangles.
    triang.set_mask(
        np.hypot(x[triang.triangles].mean(axis=1), y[triang.triangles].mean(axis=1))
        < min_radius
    )

    cplot.tripcolor(triang, z)
    plt.gca().set_aspect("equal", "datalim")


def test_tripcolor_nan():
    # a nan vertex must not affect the color of the others
    x = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    triang = tri.Triangulation(x, y, [[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]])
    z = np.array([np.nan, 1.0, 1j, -1.0, 2.0, -1j])
    cplot.tripcolor(triang, z)
    plt.gcf().canvas.draw()
    (coll,) = plt.gca().collections
    assert np.allclose(coll.get_facecolors()[1:, :3], cplot.get_srgb1(z[1:]))
    # only the triangle at the nan vertex is left out; the input is unchanged
    assert coll._triangulation.mask.tolist() == [True, False, False, False]
    assert triang.mask is None


def test_tripcolor_all_nan():
    triang = tri.Triangulation([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    cplot.tripcolor(triang, np.full(3, np.nan))
    plt.gcf().canvas.draw()
