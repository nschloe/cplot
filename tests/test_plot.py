import numpy as np

import cplot


def test_basic():
    def f(z):
        return np.sin(z**3) / z

    cplot.plot(f, (-2.0, +2.0, 400), (-2.0, +2.0, 400))


def test_keyword_only():
    import pytest

    with pytest.raises(TypeError):
        cplot.plot(np.sin, (-1, 1, 20), (-1, 1, 20), 8)


def test_plotter():
    p = cplot.Plotter((-1, 1, 20), (-1, 1, 30))
    assert p.Z.shape == (30, 20)
    p.plot(np.sin(p.Z), num_arg_steps=8, abs_step_factor=2)
    # constants broadcast
    p.plot(2.0, add_colorbars=False)


def test_nan_is_transparent():
    import matplotlib.pyplot as plt

    plt.figure()
    cplot.plot(lambda z: np.where(z.real > 0, z, np.nan), (-1, 1, 20), (-1, 1, 20))
    rgba = plt.gcf().axes[0].get_images()[0].get_array()
    assert rgba.shape == (20, 20, 4)
    assert np.all(rgba[:, :10, 3] == 0.0)
    assert np.all(rgba[:, 10:, 3] == 1.0)
    plt.close()
