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
