"""
Re-render the cplot figures used on Wikipedia with the current cplot.

The originals were uploaded to Wikimedia Commons in 2021/22 with an older cplot. The
color scheme has changed substantially since, so by Commons' guideline
<https://commons.wikimedia.org/wiki/Commons:Overwriting_existing_files> the new
renderings are uploaded under new file names and then swapped into the articles.

For every figure, this script writes into the output directory

  - <new name>.png: the image,
  - <new name>.txt: the Commons description page, including the source code that
    created the image,

plus CHECKLIST.md with the upload commands, the notice for the old file pages, and
(with --usage) the articles in which the old files are currently used.

Usage:

  uv run --group figures python tools/wikipedia_figures.py [-o OUT] [--usage] [OLD ...]

Without OLD arguments, all figures are rendered; otherwise only those whose old file
name contains one of the given strings, e.g., `... wikipedia_figures.py Trig-`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing
import os
import textwrap
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

CPLOT_VERSION = version("cplot")

# helpers that are prepended to a figure's code if it uses them
HELPERS = {
    "vectorize": '''
def vectorize(fun):
    """Evaluate a scalar (mpmath) function on an array; NaN where it fails."""

    def wrapped(z):
        out = np.empty(z.shape, dtype=complex)
        for idx, val in np.ndenumerate(z):
            try:
                out[idx] = complex(fun(complex(val)))
            except Exception:
                out[idx] = np.nan
        return out

    return wrapped
''',
    "unit_disk": '''
def unit_disk(fun):
    """Evaluate fun inside the unit disk only; NaN outside."""

    def wrapped(z):
        out = np.full(z.shape, np.nan, dtype=complex)
        mask = np.abs(z) < 1
        out[mask] = fun(z[mask])
        return out

    return wrapped
''',
    "ellipj": '''
def ellipj(z, m):
    """
    Jacobi elliptic functions sn, cn, dn for complex arguments via the addition
    theorem (Abramowitz-Stegun 16.21); scipy.special.ellipj only takes real arguments.
    """
    s, c, d, _ = scipy.special.ellipj(z.real, m)
    s1, c1, d1, _ = scipy.special.ellipj(z.imag, 1 - m)
    den = c1**2 + m * s**2 * s1**2
    sn = (s * d1 + 1j * c * d * s1 * c1) / den
    cn = (c * c1 - 1j * s * d * s1 * d1) / den
    dn = (d * c1 * d1 - 1j * m * s * c * s1) / den
    return sn, cn, dn
''',
}


@dataclass
class Figure:
    old: str
    new: str
    description: str
    fun: str
    x: tuple[float, float]
    y: tuple[float, float]
    imports: list[str] = field(default_factory=list)
    setup: str = ""
    helpers: list[str] = field(default_factory=list)
    # extra remark for the checklist, e.g., captions that need updating
    note: str = ""
    # match the layout of the old file
    colorbars: bool = True
    axes_labels: bool = True
    # Commons categories; default: Complex color plots
    categories: list[str] = field(default_factory=list)

    def code(self, n: int = 800) -> str:
        m = round(n * (self.y[1] - self.y[0]) / (self.x[1] - self.x[0]))
        imports = [
            "import cplot",
            "import matplotlib.pyplot as plt",
            "import numpy as np",
        ]
        imports += self.imports
        blocks = ["\n".join(imports)]
        blocks += [HELPERS[h].strip() for h in self.helpers]
        if self.setup:
            blocks.append(textwrap.dedent(self.setup).strip())
        blocks.append(
            f"cplot.plot(\n    {self.fun},\n"
            f"    ({self.x[0]}, {self.x[1]}, {n}),\n"
            f"    ({self.y[0]}, {self.y[1]}, {m}),\n"
            + ("" if self.colorbars else "    add_colorbars=False,\n")
            + ("" if self.axes_labels else "    add_axes_labels=False,\n")
            + ")\n"
            f'plt.savefig("{self.new}", dpi=200, bbox_inches="tight")'
        )
        return "\n\n\n".join(blocks) + "\n"


# the caption suffix that explains the color scheme
LEGEND = (
    "The hue encodes the argument of the function value (red: positive real, "
    "cyan: negative real), the lightness its absolute value (black: 0, white: ∞)."
)

FIGURES = [
    Figure(
        old="Complex-plot.png",
        new="Domain coloring of a rational function.png",
        description="Domain coloring of the function "
        "{{math|''f''(''z'') {{=}} {{sfrac|(''z''<sup>2</sup> − 1)(''z'' − 2 − ''i'')"
        "<sup>2</sup>|''z''<sup>2</sup> + 2 + 2''i''}}}}, with zeros at ±1 and 2 + ''i'' "
        "(double), and poles at the square roots of −2 − 2''i''.",
        fun="lambda z: (z**2 - 1) * (z - 2 - 1j) ** 2 / (z**2 + 2 + 2j)",
        x=(-2, 3),
        y=(-2, 3),
        categories=["Complex plots color maps"],
    ),
    Figure(
        old="ComplexErfz.png",
        new="Domain coloring of the error function.png",
        description="Domain coloring of the [[:en:Error function|error function]] "
        "{{math|erf(''z'')}}.",
        fun="erf",
        imports=["from scipy.special import erf"],
        x=(-3, 3),
        y=(-3, 3),
        categories=["Complex color plots", "Error function"],
    ),
    Figure(
        old="ComplexExp2.png",
        new="Domain coloring of exp(-z^2).png",
        description="Domain coloring of the Gaussian function "
        "{{math|exp(−''z''<sup>2</sup>)}}.",
        fun="lambda z: np.exp(-(z**2))",
        x=(-3, 3),
        y=(-3, 3),
        categories=["Complex color plots of exponential function"],
    ),
    Figure(
        old="Complex log domain.svg",
        new="Domain coloring of the complex logarithm.png",
        description="Domain coloring of the principal branch of the "
        "[[:en:Complex logarithm|complex logarithm]] {{math|Log(''z'')}}, with the "
        "branch cut along the negative real axis.",
        fun="np.log",
        x=(-2, 2),
        y=(-2, 2),
        categories=["Complex color plots", "Complex logarithm"],
        note="en:Logarithm shows the file with `class=skin-invert-image`; remove it, inverting would garble the colors in dark mode.",
    ),
    Figure(
        old="Cosc.svg",
        new="Domain coloring of the cosine integral.png",
        description="Domain coloring of the "
        "[[:en:Trigonometric integral|cosine integral]] {{math|Ci(''z'')}}, with the "
        "branch cut along the negative real axis.",
        fun="lambda z: sici(z)[1]",
        imports=["from scipy.special import sici"],
        x=(-15, 15),
        y=(-15, 15),
    ),
    Figure(
        old="Cplot Lambert W.png",
        new="Domain coloring of the Lambert W function.png",
        description="Domain coloring of the principal branch of the "
        "[[:en:Lambert W function|Lambert W function]], with the branch cut along the "
        "real axis left of −1/''e''.",
        fun="lambertw",
        imports=["from scipy.special import lambertw"],
        x=(-2, 2),
        y=(-2, 2),
        categories=["Complex color plots", "Lambert W function"],
    ),
    Figure(
        old="Cplot Lambert series.png",
        new="Domain coloring of the Lambert series S(q).png",
        description="Domain coloring of the [[:en:Lambert series|Lambert series]] "
        "{{math|''S''(''q'') {{=}} Σ ''q''<sup>''n''</sup> / (1 − ''q''<sup>''n''</sup>)}} "
        "in the unit disk.",
        helpers=["unit_disk"],
        setup="""
        def lambert_series(q, n=100):
            out = np.zeros_like(q)
            qn = q.copy()
            for _ in range(n):
                out += qn / (1 - qn)
                qn *= q
            return out
        """,
        fun="unit_disk(lambert_series)",
        x=(-1, 1),
        y=(-1, 1),
    ),
    Figure(
        old="Cplot of Jacobi theta 1.svg",
        new="Domain coloring of the Jacobi theta function theta 1.png",
        description="Domain coloring of the [[:en:Theta function|Jacobi theta function]] "
        "{{math|''θ''<sub>1</sub>(''z'', ''q'')}} with nome "
        "{{math|''q'' {{=}} 0.1 ''e''<sup>0.1''iπ''</sup>}}.",
        imports=["from mpmath import fp"],
        helpers=["vectorize"],
        fun="vectorize(lambda z: fp.jtheta(1, z, 0.1 * np.exp(0.1j * np.pi)))",
        x=(-8, 8),
        y=(-8, 8),
    ),
    Figure(
        old="Cplot of exp(1z).png",
        new="Domain coloring of exp(1 over z).png",
        description="Domain coloring of {{math|exp(1/''z'')}}, centered at the "
        "[[:en:Essential singularity|essential singularity]] at 0.",
        fun="lambda z: np.exp(1 / z)",
        x=(-1, 1),
        y=(-1, 1),
        categories=["Complex color plots of exponential function"],
    ),
    Figure(
        old="Cplot zeta.svg",
        new="Domain coloring of the Riemann zeta function.png",
        description="Domain coloring of the "
        "[[:en:Riemann zeta function|Riemann zeta function]] {{math|''ζ''(''z'')}}.",
        imports=["from mpmath import fp"],
        helpers=["vectorize"],
        fun="vectorize(fp.zeta)",
        x=(-20, 20),
        y=(-30, 30),
        categories=["Complex color plots", "Riemann zeta function"],
    ),
    Figure(
        old="Digamma.png",
        new="Domain coloring of the digamma function.png",
        description="Domain coloring of the [[:en:Digamma function|digamma function]] "
        "{{math|''ψ''(''z'')}}.",
        fun="digamma",
        imports=["from scipy.special import digamma"],
        x=(-5, 5),
        y=(-5, 5),
        categories=[
            "Complex color plots of gamma and related functions",
            "Digamma function",
        ],
    ),
    Figure(
        old="Dirichlet eta function.png",
        new="Domain coloring of the Dirichlet eta function.png",
        description="Domain coloring of the "
        "[[:en:Dirichlet eta function|Dirichlet eta function]] "
        "{{math|''η''(''z'') {{=}} (1 − 2<sup>1 − ''z''</sup>) ''ζ''(''z'')}}.",
        imports=["from mpmath import fp"],
        helpers=["vectorize"],
        fun="vectorize(fp.altzeta)",
        x=(-15, 15),
        y=(-30, 30),
        categories=["Complex color plots", "Dirichlet eta function"],
    ),
    *[
        Figure(
            old=old,
            new=f"Domain coloring of the Jacobi elliptic function {name} (k=0.8).png",
            description="Domain coloring of the "
            "[[:en:Jacobi elliptic functions|Jacobi elliptic function]] "
            f"{{{{math|{name}(''z'', ''k'')}}}} with modulus ''k'' = 0.8, i.e., "
            "parameter ''m'' = ''k''<sup>2</sup> = 0.64.",
            imports=["import scipy.special"],
            helpers=["ellipj"],
            fun=fun,
            x=(-6.5, 6.5),
            y=(-6.5, 6.5),
            colorbars=False,
            categories=[
                "Complex color plots of elliptic functions",
                "Jacobi elliptic functions",
            ],
        )
        for old, name, fun in [
            ("Ellipj-sn-08.png", "sn", "lambda z: ellipj(z, 0.64)[0]"),
            ("Ellipj-cn08.png", "cn", "lambda z: ellipj(z, 0.64)[1]"),
            ("Ellipj-dn08.png", "dn", "lambda z: ellipj(z, 0.64)[2]"),
            (
                "Ellipj-sc08.png",
                "sc",
                "lambda z: ellipj(z, 0.64)[0] / ellipj(z, 0.64)[1]",
            ),
        ]
    ],
    Figure(
        old="Euler function.png",
        new="Domain coloring of the Euler function.png",
        description="Domain coloring of the [[:en:Euler function|Euler function]] "
        "{{math|''ϕ''(''q'') {{=}} Π (1 − ''q''<sup>''k''</sup>)}} in the unit disk.",
        helpers=["unit_disk"],
        setup="""
        def euler_function(q, n=1000):
            out = np.ones_like(q)
            qk = q.copy()
            for _ in range(n):
                out *= 1 - qk
                qk *= q
            return out
        """,
        fun="unit_disk(euler_function)",
        x=(-1, 1),
        y=(-1, 1),
    ),
    Figure(
        old="Exp-complex-cplot.svg",
        new="Domain coloring of the exponential function.png",
        description="Domain coloring of the "
        "[[:en:Exponential function|exponential function]] {{math|exp(''z'')}}.",
        fun="np.exp",
        x=(-6, 6),
        y=(-6, 6),
        categories=["Complex color plots of exponential function"],
    ),
    Figure(
        old="Faddeeva.svg",
        new="Domain coloring of the Faddeeva function.png",
        description="Domain coloring of the "
        "[[:en:Faddeeva function|Faddeeva function]] {{math|''w''(''z'')}}.",
        fun="wofz",
        imports=["from scipy.special import wofz"],
        x=(-4, 4),
        y=(-4, 4),
    ),
    Figure(
        old="Fresnel C with domain coloring.svg",
        new="Domain coloring of the Fresnel integral C.png",
        description="Domain coloring of the [[:en:Fresnel integral|Fresnel integral]] "
        "{{math|''C''(''z'')}}.",
        fun="lambda z: fresnel(z)[1]",
        imports=["from scipy.special import fresnel"],
        x=(-4, 4),
        y=(-4, 4),
    ),
    Figure(
        old="Fresnel S with domain coloring.svg",
        new="Domain coloring of the Fresnel integral S.png",
        description="Domain coloring of the [[:en:Fresnel integral|Fresnel integral]] "
        "{{math|''S''(''z'')}}.",
        fun="lambda z: fresnel(z)[0]",
        imports=["from scipy.special import fresnel"],
        x=(-4, 4),
        y=(-4, 4),
    ),
    Figure(
        old="Gamma cplot.svg",
        new="Domain coloring of the gamma function.png",
        description="Domain coloring of the [[:en:Gamma function|gamma function]] "
        "{{math|Γ(''z'')}}.",
        fun="gamma",
        imports=["from scipy.special import gamma"],
        x=(-6, 6),
        y=(-6, 6),
        categories=["Complex color plots of gamma and related functions"],
        note="The en:Gamma function caption says that the contour plot of the modulus is displayed; the new rendering has no contour lines.",
    ),
    Figure(
        old="Integral sine in the complex plain.svg",
        new="Domain coloring of the sine integral.png",
        description="Domain coloring of the "
        "[[:en:Trigonometric integral|sine integral]] {{math|Si(''z'')}}.",
        fun="lambda z: sici(z)[0]",
        imports=["from scipy.special import sici"],
        x=(-15, 15),
        y=(-15, 15),
    ),
    Figure(
        old="Reciprocal-gamma-domain-coloring.png",
        new="Domain coloring of the reciprocal gamma function.png",
        description="Domain coloring of the "
        "[[:en:Reciprocal gamma function|reciprocal gamma function]] "
        "{{math|1/Γ(''z'')}}.",
        fun="rgamma",
        imports=["from scipy.special import rgamma"],
        x=(-5, 5),
        y=(-5, 5),
        categories=["Complex color plots of gamma and related functions"],
    ),
    Figure(
        old="Riemann Xi cplot.svg",
        new="Domain coloring of the Riemann xi function.png",
        description="Domain coloring of the "
        "[[:en:Riemann Xi function|Riemann xi function]] "
        "{{math|''ξ''(''z'') {{=}} ½ ''z''(''z'' − 1) ''π''<sup>−''z''/2</sup> "
        "Γ(''z''/2) ''ζ''(''z'')}}.",
        imports=["from mpmath import fp"],
        helpers=["vectorize"],
        setup="""
        def xi(z):
            return 0.5 * z * (z - 1) * fp.pi ** (-z / 2) * fp.gamma(z / 2) * fp.zeta(z)
        """,
        fun="vectorize(xi)",
        x=(-40, 40),
        y=(-40, 40),
        categories=["Complex color plots", "Riemann zeta function"],
    ),
    Figure(
        old="Sin1z-cplot.svg",
        new="Domain coloring of sin(1 over z).png",
        description="Domain coloring of {{math|sin(1/''z'')}}, which has an "
        "[[:en:Essential singularity|essential singularity]] at 0.",
        fun="lambda z: np.sin(1 / z)",
        x=(-3, 3),
        y=(-3, 3),
    ),
    Figure(
        old="Sinc cplot.svg",
        new="Domain coloring of the sinc function.png",
        description="Domain coloring of the normalized "
        "[[:en:Sinc function|sinc function]] {{math|sin(''πz'') / (''πz'')}}.",
        fun="np.sinc",
        x=(-3, 3),
        y=(-3, 3),
    ),
    *[
        Figure(
            old=f"Trig-{name}.png",
            new=f"Domain coloring of the {long} function.png",
            description=f"Domain coloring of the "
            f"[[:en:Trigonometric functions|{long} function]] "
            f"{{{{math|{name}(''z'')}}}}.",
            fun=fun,
            x=(-5, 5),
            y=(-5, 5),
            # shown frameless in a grid of six in the article
            colorbars=False,
            axes_labels=False,
            categories=["Complex color plots", "Trigonometric functions"],
        )
        for name, long, fun in [
            ("sin", "sine", "np.sin"),
            ("cos", "cosine", "np.cos"),
            ("tan", "tangent", "np.tan"),
            ("cot", "cotangent", "lambda z: 1 / np.tan(z)"),
            ("sec", "secant", "lambda z: 1 / np.cos(z)"),
            ("csc", "cosecant", "lambda z: 1 / np.sin(z)"),
        ]
    ],
    *[
        Figure(
            old=old,
            new=f"Domain coloring of the Z function, {a} to {b}.png",
            description="Domain coloring of the [[:en:Z function|Riemann–Siegel Z "
            "function]] {{math|''Z''(''z'')}}, which is real on the real axis. Its real "
            "zeros are the nontrivial zeros of the Riemann zeta function.",
            imports=["from mpmath import fp"],
            helpers=["vectorize"],
            fun="vectorize(fp.siegelz)",
            x=(a, b),
            y=(a, b),
            categories=["Complex color plots", "Riemann zeta function"],
        )
        for old, a, b in [
            ("Z function in the complex plane, -5, 5.svg", -5, 5),
            ("Z function in the complex plane, -40 -- 40.svg", -40, 40),
        ]
    ],
]


def description_page(fig: Figure) -> str:
    today = datetime.date.today().isoformat()
    categories = fig.categories or ["Complex color plots"]
    return (
        "== {{int:filedesc}} ==\n"
        "{{Information\n"
        f"|description={{{{en|1={fig.description} {LEGEND} Created with "
        f"[https://github.com/nschloe/cplot cplot] {CPLOT_VERSION}.}}}}\n"
        f"|date={today}\n"
        "|source={{own}}\n"
        "|author=[[User:Nschloe|Nschloe]]\n"
        f"|other versions=[[:File:{fig.old}]] (rendered with an older cplot)\n"
        "}}\n\n"
        "== Source code ==\n"
        '<syntaxhighlight lang="python">\n'
        f"{fig.code()}"
        "</syntaxhighlight>\n\n"
        "== {{int:license-header}} ==\n"
        "{{self|cc-by-sa-4.0}}\n\n" + "\n".join(f"[[Category:{c}]]" for c in categories)
    ) + "\n"


def render(fig: Figure, out_dir: Path) -> tuple[str, float]:
    t = time.perf_counter()
    cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        exec(fig.code(), {"__name__": "__figure__"})
    finally:
        os.chdir(cwd)
        import matplotlib.pyplot as plt

        plt.close("all")
    return fig.new, time.perf_counter() - t


def global_usage(titles: list[str]) -> dict[str, list[str]]:
    """Where the given Commons files are used in articles, e.g. 'en.wikipedia.org:Pi'."""
    usage: dict[str, list[str]] = {t: [] for t in titles}
    for k in range(0, len(titles), 50):
        params = {
            "action": "query",
            "titles": "|".join(f"File:{t}" for t in titles[k : k + 50]),
            "prop": "globalusage",
            "gunamespace": "0",
            "gulimit": "500",
            "format": "json",
        }
        while True:
            url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
                params
            )
            request = urllib.request.Request(
                url, headers={"User-Agent": "cplot-tools/0.1"}
            )
            with urllib.request.urlopen(request) as response:
                data = json.load(response)
            for page in data["query"]["pages"].values():
                for u in page.get("globalusage", []):
                    usage[page["title"].removeprefix("File:")].append(
                        f"{u['wiki']}: {u['title'].replace('_', ' ')}"
                    )
            if "continue" not in data:
                break
            params.update(data["continue"])
    return usage


def checklist(figures: list[Figure], usage: dict[str, list[str]] | None) -> str:
    lines = [
        "# Updating the cplot figures on Wikipedia",
        "",
        "1. Upload each new file, either via <https://commons.wikimedia.org/wiki/"
        "Special:Upload> (paste the .txt as page text) or with pywikibot, e.g.,",
        "   `pwb upload -keep -abortonwarn -descfile:'<new>.txt' '<new>.png'`.",
        "2. Add the notice below to the old file page.",
        "3. Replace the old by the new file in the articles; check captions that "
        "describe the old look (contour lines, specific colors). Remove "
        "`class=skin-invert-image` if present (dark mode would invert the colors).",
        "",
    ]
    for fig in figures:
        lines += [
            f"## {fig.new}",
            "",
            f"- old: [[:File:{fig.old}]]",
            f"- notice for the old page: `{{{{Superseded|{fig.new}|Re-rendered with "
            f"cplot {CPLOT_VERSION}}}}}`",
        ]
        if fig.note:
            lines.append(f"- **note:** {fig.note}")
        if usage is not None:
            uses = usage.get(fig.old, [])
            lines.append(f"- used in {len(uses)} article(s):")
            lines += [f"  - [ ] {u}" for u in uses]
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument(
        "only", nargs="*", help="only figures whose old name contains this"
    )
    parser.add_argument("-o", "--out", default="wikipedia", help="output directory")
    parser.add_argument(
        "--usage", action="store_true", help="look up the articles using the old files"
    )
    args = parser.parse_args()

    figures = [
        f for f in FIGURES if not args.only or any(s in f.old for s in args.only)
    ]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fig in figures:
        (out_dir / fig.new).with_suffix(".txt").write_text(description_page(fig))

    usage = global_usage([f.old for f in figures]) if args.usage else None
    (out_dir / "CHECKLIST.md").write_text(checklist(figures, usage))

    # The "fork" context lets the workers inherit FIGURES.
    with multiprocessing.get_context("fork").Pool() as pool:
        jobs = [(fig, out_dir.resolve()) for fig in figures]
        for name, dt in pool.starmap(render, jobs):
            print(f"{dt:6.1f} s  {name}", flush=True)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("agg")
    main()
