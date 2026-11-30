from importlib.metadata import version

from ._colors import get_srgb1, scale_abs, scale_abs_inv
from ._main import Plotter, plot, plot_abs, plot_arg, plot_phase
from ._riemann_sphere import riemann_sphere
from ._tri import tripcolor

__version__ = version("cplot")

__all__ = [
    "get_srgb1",
    "scale_abs",
    "scale_abs_inv",
    "plot",
    "plot_arg",
    "plot_abs",
    "plot_phase",
    #
    "riemann_sphere",
    #
    "tripcolor",
    #
    "Plotter",
    #
    "__version__",
]
