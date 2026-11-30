from importlib.metadata import version

from ._colors import get_srgb1, scale_abs, scale_abs_inv
from ._main import Plotter, plot
from ._riemann_sphere import riemann_sphere
from ._tri import tripcolor

__version__ = version("cplot")

__all__ = [
    "get_srgb1",
    "scale_abs",
    "scale_abs_inv",
    "plot",
    #
    "riemann_sphere",
    #
    "tripcolor",
    #
    "Plotter",
    #
    "__version__",
]
