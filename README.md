<p align="center">
  <a href="https://github.com/nschloe/cplot"><img alt="cplot" src="https://nschloe.github.io/cplot/cplot-logo.svg" width="50%"></a>
  <p align="center">Plot complex-valued functions with style.</p>
</p>

[![PyPi Version](https://img.shields.io/pypi/v/cplot.svg?style=flat-square)](https://pypi.org/project/cplot)
[![PyPI pyversions](https://img.shields.io/pypi/pyversions/cplot.svg?style=flat-square)](https://pypi.org/pypi/cplot/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.5599493.svg)](https://doi.org/10.5281/zenodo.5599493)

cplot helps plotting complex-valued functions in a visually appealing manner.

Install with

```
pip install cplot
```

and use as

```python
import numpy as np

import cplot


def f(z):
    return np.sin(z**3) / z


plt = cplot.plot(
    f,
    (-2.0, +2.0),
    (-2.0, +2.0),
    # num_arg_steps: int = 0,
    # abs_step_factor: float = 0,
    # add_colorbars: bool = True,
    # add_axes_labels: bool = True,
    # saturation_adjustment: float = 1.28,
    # supersampling: int = 4,
)
plt.show()
```

<p align="center">
  <img src="https://nschloe.github.io/cplot/sinz3z.png" width="60%">
</p>

See also [Wikipedia: Domain coloring](https://en.wikipedia.org/wiki/Domain_coloring).

Features of this software:

- cplot uses [OKLAB](https://bottosson.github.io/posts/oklab/), a perceptually
  uniform color space for the argument colors.
  This avoids streaks of colors occurring with other color spaces, e.g., HSL.
- The lightness encodes `abs(z)` with a fixed scaling, so plots of different functions
  are comparable: `abs(z) == 1` is mid-grey, zeros are black, poles are white, and
  `abs(1/z)` is exactly as light as `abs(z)` is dark. The scaling has fat tails, so
  lightness keeps changing over many orders of magnitude instead of saturating to
  pure black/white (see `cplot.scale_abs`).
- At any given `abs(z)`, all hues have the same luminance. This keeps the black dots
  of zeros and the white dots of poles exactly where they are, also when the colors
  around them differ a lot (as on the two sides of the real axis for real functions).
- `f` is evaluated when the figure is drawn, at exactly one point per pixel of the
  output (for the actual figure size and dpi, also in `savefig`), so the image is
  never resampled or blurred. Set the resolution via the figure size and dpi, e.g.,
  `plt.figure(figsize=(6, 6), dpi=150)` or `savefig(..., dpi=300)`.
- Pixels whose color changes strongly within the pixel, e.g., close to essential
  singularities, are adaptively supersampled and averaged in linear light, so they show
  the average color instead of a random sample (`supersampling`, default 4×4).
- For `arg(z) == 0`, the color is red, for `arg(z) == pi/2` it's yellow/olive, for `arg(z) = pi` it's teal, and for `arg(z) = -pi / 2` it's violet (the conventional red → yellow → green → cyan → blue → magenta direction).

#### Steps

To read off values precisely, the colors can be quantized in arg and/or abs direction:

```python
import numpy as np

import cplot

plt = cplot.plot(
    lambda z: np.sin(z**3) / z,
    (-2.0, +2.0),
    (-2.0, +2.0),
    num_arg_steps=16,
    abs_step_factor=2,
)
plt.show()
```

<p align="center">
  <img src="https://nschloe.github.io/cplot/sinz3z-steps.png" width="60%">
</p>

- `num_arg_steps` is the number of hues per full turn. The edges between them sit at
  `arg(z) == k * 2 * pi / num_arg_steps`; for multiples of 4, they include
  `0`, `pi / 2`, `pi`, and `-pi / 2`.
- `abs_step_factor` gives a new lightness step every time `abs(z)` grows by that
  factor, i.e., the edges sit at `abs(z) == abs_step_factor ** k`. The abs
  colorbar is labeled at `1 / abs_step_factor`, `1`, and `abs_step_factor` to show
  the step size.

Both default to 0 (no quantization). The colorbars are quantized in the same way. The
steps are antialiased, and where they would get narrower than a few pixels, e.g., close
to zeros and poles, the coloring smoothly turns back to the unquantized one.

Other useful functions:

<!--pytest.mark.skip-->

```python
# There is a tripcolor function as well for triangulated 2D domains
cplot.tripcolor(triang, z)

# The function get_srgb1 returns the SRGB1 triple for every complex input value.
# (Accepts arrays, too.)
z = 2 + 5j
val = cplot.get_srgb1(z)
```

#### Riemann sphere

<p align="center">
  <img src="https://nschloe.github.io/cplot/riemann-log.png" width="60%">
</p>

cplot can also plot functions on the [Riemann
sphere](https://en.wikipedia.org/wiki/Riemann_sphere), a mapping of the complex
plane to the unit ball.

<!--pytest-codeblocks:importorskip(pyvista)-->

```python
import cplot
import numpy as np

cplot.riemann_sphere(np.log)
```

#### Gallery

All plots are created with default settings.

| <img src="https://nschloe.github.io/cplot/z1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/z2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/z3.png" width="70%"> |
| :------------------------------------------------------------: | :------------------------------------------------------------: | :------------------------------------------------------------: |
|                            `z ** 1`                            |                            `z ** 2`                            |                            `z ** 3`                            |

<details>
<summary>Many more plots</summary>

Poles: the colors go around in the opposite direction, once per order.

| <img src="https://nschloe.github.io/cplot/1z.png" width="70%"> | <img src="https://nschloe.github.io/cplot/1z2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/1z3.png" width="70%"> |
| :------------------------------------------------------------: | :-------------------------------------------------------------: | :-------------------------------------------------------------: |
|                            `1 / z`                             |                          `1 / z ** 2`                           |                          `1 / z ** 3`                           |

[Möbius transformations](https://en.wikipedia.org/wiki/M%C3%B6bius_transformation) map circles to circles.

| <img src="https://nschloe.github.io/cplot/moebius1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/moebius2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/moebius3.png" width="70%"> |
| :------------------------------------------------------------------: | :------------------------------------------------------------------: | :------------------------------------------------------------------: |
|                         `(z + 1) / (z - 1)`                          |                    Another Möbius transformation                     |                    A third Möbius transformation                     |

Not holomorphic. Note how `np.conj` reverses the order of the colors around the zero.

| <img src="https://nschloe.github.io/cplot/re.png" width="70%"> | <img src="https://nschloe.github.io/cplot/z-absz.png" width="70%"> | <img src="https://nschloe.github.io/cplot/conj.png" width="70%"> |
| :------------------------------------------------------------: | :----------------------------------------------------------------: | :--------------------------------------------------------------: |
|                           `np.real`                            |                            `z / abs(z)`                            |                            `np.conj`                             |

| <img src="https://nschloe.github.io/cplot/z6+1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/z6-1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/z-6+1.png" width="70%"> |
| :--------------------------------------------------------------: | :--------------------------------------------------------------: | :---------------------------------------------------------------: |
|                           `z ** 6 + 1`                           |   [`z ** 6 - 1`](https://en.wikipedia.org/wiki/Root_of_unity)    |                          `z ** (-6) + 1`                          |

| <img src="https://nschloe.github.io/cplot/zz.png" width="70%"> | <img src="https://nschloe.github.io/cplot/1zz.png" width="70%"> | <img src="https://nschloe.github.io/cplot/z1z.png" width="70%"> |
| :------------------------------------------------------------: | :-------------------------------------------------------------: | :-------------------------------------------------------------: |
|                            `z ** z`                            |                          `(1/z) ** z`                           |                          `z ** (1/z)`                           |

numpy puts the branch cuts of roots on the negative real axis.

| <img src="https://nschloe.github.io/cplot/root2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/root3.png" width="70%"> | <img src="https://nschloe.github.io/cplot/root4.png" width="70%"> |
| :---------------------------------------------------------------: | :---------------------------------------------------------------: | :---------------------------------------------------------------: |
|                             `np.sqrt`                             |                           `z ** (1/3)`                            |                           `z ** (1/4)`                            |

The first two functions are equal algebraically, but their branch cuts differ: `np.sqrt(z**2 - 1)` is cut along [-1, 1] _and_ the imaginary axis. The [Joukowski map](https://en.wikipedia.org/wiki/Joukowsky_transform) squashes the unit circle onto [-2, 2]; its inverse is `(z ± sqrt(z**2 - 4)) / 2`.

| <img src="https://nschloe.github.io/cplot/sqrt-z2-1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/sqrt-z-1-sqrt-z+1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/joukowski.png" width="70%"> |
| :-------------------------------------------------------------------: | :---------------------------------------------------------------------------: | :-------------------------------------------------------------------: |
|                          `np.sqrt(z**2 - 1)`                          |                       `np.sqrt(z - 1) * np.sqrt(z + 1)`                       |                              `z + 1 / z`                              |

Inverses of exp-like functions; the Lambert W function inverts `z * exp(z)`.

| <img src="https://nschloe.github.io/cplot/log.png" width="70%"> | <img src="https://nschloe.github.io/cplot/loglog.png" width="70%"> |  <img src="https://nschloe.github.io/cplot/lambertw.png" width="70%">  |
| :-------------------------------------------------------------: | :----------------------------------------------------------------: | :--------------------------------------------------------------------: |
|       [`np.log`](https://en.wikipedia.org/wiki/Logarithm)       |                        `np.log(np.log(z))`                         | [Lambert W function](https://en.wikipedia.org/wiki/Lambert_W_function) |

Approximating `exp`: The zeros of the degree-30 Taylor polynomial `p(30 z)` line up along the [Szegő curve](https://en.wikipedia.org/wiki/Szeg%C5%91_limit_theorems) `|z exp(1 - z)| = 1` (shown is `p(30 z) / exp(30 z)`). The [5/5] [Padé approximant](https://en.wikipedia.org/wiki/Pad%C3%A9_approximant) has all zeros in the left and all poles in the right half-plane.

| <img src="https://nschloe.github.io/cplot/exp.png" width="70%"> | <img src="https://nschloe.github.io/cplot/exp-taylor-szego.png" width="70%"> | <img src="https://nschloe.github.io/cplot/pade-exp.png" width="70%"> |
| :-------------------------------------------------------------: | :--------------------------------------------------------------------------: | :------------------------------------------------------------------: |
|                            `np.exp`                             |                        Taylor polynomial of degree 30                        |                        [5/5] Padé approximant                        |

Other bases and exponents: `1j ** z = exp(1j * pi / 2 * z)` is a rotated `exp`; in `z ** 1j = exp(1j * log(z))`, modulus and argument swap roles.

| <img src="https://nschloe.github.io/cplot/exp2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/i-pow-z.png" width="70%"> | <img src="https://nschloe.github.io/cplot/z-pow-i.png" width="70%"> |
| :--------------------------------------------------------------: | :-----------------------------------------------------------------: | :-----------------------------------------------------------------: |
|                            `np.exp2`                             |                              `1j ** z`                              |                              `z ** 1j`                              |

Essential singularities at 0: Near it, the functions attain every complex value, with at most one exception ([Picard](https://en.wikipedia.org/wiki/Picard_theorem)).

| <img src="https://nschloe.github.io/cplot/exp1z.png" width="70%"> | <img src="https://nschloe.github.io/cplot/zsin1z.png" width="70%"> | <img src="https://nschloe.github.io/cplot/cos1z.png" width="70%"> |
| :---------------------------------------------------------------: | :----------------------------------------------------------------: | :---------------------------------------------------------------: |
|                          `np.exp(1 / z)`                          |                        `z * np.sin(1 / z)`                         |                          `np.cos(1 / z)`                          |

The Gaussian, its integral, and the Faddeeva function `w(z) = exp(-z**2) * erfc(-1j * z)`.

| <img src="https://nschloe.github.io/cplot/exp-z2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/erf.png" width="70%"> | <img src="https://nschloe.github.io/cplot/faddeeva.png" width="70%"> |
| :----------------------------------------------------------------: | :-------------------------------------------------------------: | :------------------------------------------------------------------: |
|                          `exp(- z ** 2)`                           | [Error function](https://en.wikipedia.org/wiki/Error_function)  | [Faddeeva function](https://en.wikipedia.org/wiki/Faddeeva_function) |

More relatives of the error function.

| <img src="https://nschloe.github.io/cplot/fresnel-s.png" width="70%"> | <img src="https://nschloe.github.io/cplot/fresnel-c.png" width="70%"> | <img src="https://nschloe.github.io/cplot/dawson.png" width="70%"> |
| :-------------------------------------------------------------------: | :-------------------------------------------------------------------: | :----------------------------------------------------------------: |
|      [Fresnel S](https://en.wikipedia.org/wiki/Fresnel_integral)      |      [Fresnel C](https://en.wikipedia.org/wiki/Fresnel_integral)      |  [Dawson function](https://en.wikipedia.org/wiki/Dawson_function)  |

Rational functions. The poles at ±i make polynomial interpolation of `1 / (1 + x ** 2)` on the real line fail ([Runge](https://en.wikipedia.org/wiki/Runge%27s_phenomenon)). A [Blaschke product](https://en.wikipedia.org/wiki/Blaschke_product) has modulus 1 on the unit circle.

| <img src="https://nschloe.github.io/cplot/11z2.png" width="70%"> |                           <img src="https://nschloe.github.io/cplot/fibonacci.png" width="70%">                           | <img src="https://nschloe.github.io/cplot/blaschke.png" width="70%"> |
| :--------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------: |
|                        `1 / (1 + z ** 2)`                        | `1 / (1 - z - z ** 2)`, [generating function](https://en.wikipedia.org/wiki/Generating_function) of the Fibonacci numbers |                   Blaschke product with five zeros                   |

The zeros of orthogonal polynomials are on [-1, 1]. Those of polynomials with random coefficients cluster around the unit circle.

|    <img src="https://nschloe.github.io/cplot/chebyshev-t10.png" width="70%">    |   <img src="https://nschloe.github.io/cplot/legendre-p10.png" width="70%">    | <img src="https://nschloe.github.io/cplot/kac-polynomial.png" width="70%">  |
| :-----------------------------------------------------------------------------: | :---------------------------------------------------------------------------: | :-------------------------------------------------------------------------: |
| [Chebyshev polynomial](https://en.wikipedia.org/wiki/Chebyshev_polynomials) T₁₀ | [Legendre polynomial](https://en.wikipedia.org/wiki/Legendre_polynomials) P₁₀ | [Kac polynomial](https://en.wikipedia.org/wiki/Kac_polynomial) of degree 50 |

| <img src="https://nschloe.github.io/cplot/sin.png" width="70%"> | <img src="https://nschloe.github.io/cplot/cos.png" width="70%"> | <img src="https://nschloe.github.io/cplot/tan.png" width="70%"> |
| :-------------------------------------------------------------: | :-------------------------------------------------------------: | :-------------------------------------------------------------: |
|                            `np.sin`                             |                            `np.cos`                             |                            `np.tan`                             |

| <img src="https://nschloe.github.io/cplot/sec.png" width="70%"> | <img src="https://nschloe.github.io/cplot/csc.png" width="70%"> | <img src="https://nschloe.github.io/cplot/cot.png" width="70%"> |
| :-------------------------------------------------------------: | :-------------------------------------------------------------: | :-------------------------------------------------------------: |
|                              `sec`                              |                              `csc`                              |                              `cot`                              |

| <img src="https://nschloe.github.io/cplot/sinh.png" width="70%"> | <img src="https://nschloe.github.io/cplot/cosh.png" width="70%"> | <img src="https://nschloe.github.io/cplot/tanh.png" width="70%"> |
| :--------------------------------------------------------------: | :--------------------------------------------------------------: | :--------------------------------------------------------------: |
| [`np.sinh`](https://en.wikipedia.org/wiki/Hyperbolic_functions)  |                            `np.cosh`                             |                            `np.tanh`                             |

| <img src="https://nschloe.github.io/cplot/sech.png" width="70%"> | <img src="https://nschloe.github.io/cplot/csch.png" width="70%"> | <img src="https://nschloe.github.io/cplot/coth.png" width="70%"> |
| :--------------------------------------------------------------: | :--------------------------------------------------------------: | :--------------------------------------------------------------: |
|                       secans hyperbolicus                        |                      cosecans hyperbolicus                       |                      cotangent hyperbolicus                      |

| <img src="https://nschloe.github.io/cplot/arcsin.png" width="70%"> | <img src="https://nschloe.github.io/cplot/arccos.png" width="70%"> | <img src="https://nschloe.github.io/cplot/arctan.png" width="70%"> |
| :----------------------------------------------------------------: | :----------------------------------------------------------------: | :----------------------------------------------------------------: |
|                            `np.arcsin`                             |                            `np.arccos`                             |                            `np.arctan`                             |

| <img src="https://nschloe.github.io/cplot/arcsinh.png" width="70%"> | <img src="https://nschloe.github.io/cplot/arccosh.png" width="70%"> | <img src="https://nschloe.github.io/cplot/arctanh.png" width="70%"> |
| :-----------------------------------------------------------------: | :-----------------------------------------------------------------: | :-----------------------------------------------------------------: |
|                            `np.arcsinh`                             |                            `np.arccosh`                             |                            `np.arctanh`                             |

S-shaped on the real line, but very different in the complex plane.

|           <img src="https://nschloe.github.io/cplot/sigmoid.png" width="70%">            |   <img src="https://nschloe.github.io/cplot/gudermannian.png" width="70%">   | <img src="https://nschloe.github.io/cplot/exp1z1.png" width="70%"> |
| :--------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------: | :----------------------------------------------------------------: |
| [Logistic function](https://en.wikipedia.org/wiki/Logistic_function) `1 / (1 + exp(-z))` | [Gudermannian function](https://en.wikipedia.org/wiki/Gudermannian_function) |                      `1 / (1 + exp(-1 / z))`                       |

| <img src="https://nschloe.github.io/cplot/sinz-z.png" width="70%"> | <img src="https://nschloe.github.io/cplot/cosz-z.png" width="70%"> | <img src="https://nschloe.github.io/cplot/tanz-z.png" width="70%"> |
| :----------------------------------------------------------------: | :----------------------------------------------------------------: | :----------------------------------------------------------------: |
| [Sinc, `sin(z) / z`](https://en.wikipedia.org/wiki/Sinc_function)  |                            `cos(z) / z`                            |                            `tan(z) / z`                            |

Si and Shi are related by a rotation: `Shi(z) = -1j * Si(1j * z)`.

|       <img src="https://nschloe.github.io/cplot/si.png" width="70%">       | <img src="https://nschloe.github.io/cplot/ci.png" width="70%"> | <img src="https://nschloe.github.io/cplot/shi.png" width="70%"> |
| :------------------------------------------------------------------------: | :------------------------------------------------------------: | :-------------------------------------------------------------: |
| [Integral sine _Si_](https://en.wikipedia.org/wiki/Trigonometric_integral) |                      Integral cosine _Ci_                      |                 Hyperbolic integral sine _Shi_                  |

`li(z) = Ei(log(z))`

|       <img src="https://nschloe.github.io/cplot/exp1.png" width="70%">        | <img src="https://nschloe.github.io/cplot/expi.png" width="70%"> |             <img src="https://nschloe.github.io/cplot/li.png" width="70%">             |
| :---------------------------------------------------------------------------: | :--------------------------------------------------------------: | :------------------------------------------------------------------------------------: |
| [Exponential integral](https://en.wikipedia.org/wiki/Exponential_integral) E1 |                     Exponential integral Ei                      | [Logarithmic integral](https://en.wikipedia.org/wiki/Logarithmic_integral_function) li |

`Li_s(z) = sum(z ** k / k ** s)`. The singularity at z = 1 gets milder as s grows.

|       <img src="https://nschloe.github.io/cplot/polylog1.png" width="70%">       | <img src="https://nschloe.github.io/cplot/polylog2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/polylog3.png" width="70%"> |
| :------------------------------------------------------------------------------: | :------------------------------------------------------------------: | :------------------------------------------------------------------: |
| [Polylogarithm](https://en.wikipedia.org/wiki/Polylogarithm) Li₁ = `-log(1 - z)` |                          Li₂ (dilogarithm)                           |                          Li₃ (trilogarithm)                          |

The Bernoulli function `-z * zeta(1 - z)` interpolates the Bernoulli numbers. Riemann's ξ is entire and symmetric about Re(z) = 1/2.

|   <img src="https://nschloe.github.io/cplot/zeta.png" width="70%">   | <img src="https://nschloe.github.io/cplot/bernoulli.png" width="70%"> | <img src="https://nschloe.github.io/cplot/riemann-xi.png" width="70%"> |
| :------------------------------------------------------------------: | :-------------------------------------------------------------------: | :--------------------------------------------------------------------: |
| [`mpmath.zeta`](https://en.wikipedia.org/wiki/Riemann_zeta_function) |                          Bernoulli function                           |    [Riemann-Xi](https://en.wikipedia.org/wiki/Riemann_Xi_function)     |

Dirichlet series `sum(chi(n) / n ** z)` like ζ, but with alternating coefficients; unlike ζ, they have no pole at z = 1.

|   <img src="https://nschloe.github.io/cplot/dirichlet-eta.png" width="70%">    |    <img src="https://nschloe.github.io/cplot/dirichlet-beta.png" width="70%">    |     <img src="https://nschloe.github.io/cplot/dirichlet-l3.png" width="70%">     |
| :----------------------------------------------------------------------------: | :------------------------------------------------------------------------------: | :------------------------------------------------------------------------------: |
| [Dirichlet eta function](https://en.wikipedia.org/wiki/Dirichlet_eta_function) | [Dirichlet beta function](https://en.wikipedia.org/wiki/Dirichlet_beta_function) | [Dirichlet L-function](https://en.wikipedia.org/wiki/Dirichlet_L-function) mod 3 |

ζ rotated such that the critical line is the real axis. `Z(t) = exp(1j * theta(t)) * zeta(1/2 + 1j * t)` is real on the real axis, and its real zeros are the nontrivial zeros of ζ.

| <img src="https://nschloe.github.io/cplot/zeta-critical-line.png" width="70%"> |           <img src="https://nschloe.github.io/cplot/riemann-siegel-theta.png" width="70%">           | <img src="https://nschloe.github.io/cplot/riemann-siegel-z.png" width="70%"> |
| :----------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------: |
|                              `zeta(1/2 + 1j * z)`                              | [Riemann-Siegel theta function](https://en.wikipedia.org/wiki/Riemann%E2%80%93Siegel_theta_function) |            [Z-function](https://en.wikipedia.org/wiki/Z_function)            |

|        <img src="https://nschloe.github.io/cplot/hurwitz-zeta-1-3.png" width="70%">         | <img src="https://nschloe.github.io/cplot/hurwitz-zeta-24-25.png" width="70%"> | <img src="https://nschloe.github.io/cplot/hurwitz-zeta-a-3-4i.png" width="70%"> |
| :-----------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------: | :-----------------------------------------------------------------------------: |
| [Hurwitz zeta function](https://en.wikipedia.org/wiki/Hurwitz_zeta_function) with `a = 1/3` |                     Hurwitz zeta function with `a = 24/25`                     |                     Hurwitz zeta function with `s = 3 + 4i`                     |

The reciprocal Gamma function is entire.

|   <img src="https://nschloe.github.io/cplot/gamma.png" width="70%">   | <img src="https://nschloe.github.io/cplot/reciprocal-gamma.png" width="70%"> |              <img src="https://nschloe.github.io/cplot/loggamma.png" width="70%">               |
| :-------------------------------------------------------------------: | :--------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------: |
| [`scipy.special.gamma`](https://en.wikipedia.org/wiki/Gamma_function) | [reciprocal Gamma](https://en.wikipedia.org/wiki/Reciprocal_gamma_function)  | [`scipy.special.loggamma`](https://en.wikipedia.org/wiki/Gamma_function#The_log-gamma_function) |

|    <img src="https://nschloe.github.io/cplot/digamma.png" width="70%">    | <img src="https://nschloe.github.io/cplot/polygamma1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/polygamma2.png" width="70%"> |
| :-----------------------------------------------------------------------: | :--------------------------------------------------------------------: | :--------------------------------------------------------------------: |
| [`scipy.special.digamma`](https://en.wikipedia.org/wiki/Digamma_function) |    [Polygamma 1](https://en.wikipedia.org/wiki/Polygamma_function)     |    [Polygamma 2](https://en.wikipedia.org/wiki/Polygamma_function)     |

More relatives of Gamma: `G(z + 1) = gamma(z) * G(z)`, `B(z, 1/2) = gamma(z) * gamma(1/2) / gamma(z + 1/2)`.

| <img src="https://nschloe.github.io/cplot/barnes-g.png" width="70%"> | <img src="https://nschloe.github.io/cplot/beta-z-half.png" width="70%">  |           <img src="https://nschloe.github.io/cplot/gammainc-1-3.png" width="70%">            |
| :------------------------------------------------------------------: | :----------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------: |
| [Barnes G-function](https://en.wikipedia.org/wiki/Barnes_G-function) | [Beta function](https://en.wikipedia.org/wiki/Beta_function) `B(z, 1/2)` | [Upper incomplete Gamma](https://en.wikipedia.org/wiki/Incomplete_gamma_function) `Γ(1/3, z)` |

|           <img src="https://nschloe.github.io/cplot/ellipj-sn-06.png" width="70%">            | <img src="https://nschloe.github.io/cplot/ellipj-cn-06.png" width="70%"> | <img src="https://nschloe.github.io/cplot/ellipj-dn-06.png" width="70%"> |
| :-------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------: | :----------------------------------------------------------------------: |
| [Jacobi elliptic function](https://en.wikipedia.org/wiki/Jacobi_elliptic_functions) `sn(0.6)` |                                `cn(0.6)`                                 |                                `dn(0.6)`                                 |

`℘(z) = 1 / sn(z, m) ** 2 - (1 + m) / 3` has double poles on a lattice whose shape depends on m; its derivative has triple poles.

|      <img src="https://nschloe.github.io/cplot/weierstrass-p-05.png" width="70%">       | <img src="https://nschloe.github.io/cplot/weierstrass-p-prime-05.png" width="70%"> | <img src="https://nschloe.github.io/cplot/weierstrass-p-09.png" width="70%"> |
| :-------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------: | :--------------------------------------------------------------------------: |
| [Weierstrass ℘](https://en.wikipedia.org/wiki/Weierstrass_elliptic_function), `m = 0.5` |                                   ℘′, `m = 0.5`                                    |                                 ℘, `m = 0.9`                                 |

|               <img src="https://nschloe.github.io/cplot/jtheta1.png" width="70%">                | <img src="https://nschloe.github.io/cplot/jtheta2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/jtheta3.png" width="70%"> |
| :----------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------: | :-----------------------------------------------------------------: |
| [Jacobi theta](https://en.wikipedia.org/wiki/Theta_function) 1 with `q=0.1 * exp(0.1j * np.pi))` |                  Jacobi theta 2 with the same `q`                   |                  Jacobi theta 3 with the same `q`                   |

|         <img src="https://nschloe.github.io/cplot/bessel1-1.png" width="70%">         | <img src="https://nschloe.github.io/cplot/bessel1-2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/bessel1-3.png" width="70%"> |
| :-----------------------------------------------------------------------------------: | :-------------------------------------------------------------------: | :-------------------------------------------------------------------: |
| [Bessel function](https://en.wikipedia.org/wiki/Bessel_function), first kind, order 1 |                 Bessel function, first kind, order 2                  |                 Bessel function, first kind, order 3                  |

| <img src="https://nschloe.github.io/cplot/bessel2-1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/bessel2-2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/bessel2-3.png" width="70%"> |
| :-------------------------------------------------------------------: | :-------------------------------------------------------------------: | :-------------------------------------------------------------------: |
|                 Bessel function, second kind, order 1                 |                 Bessel function, second kind, order 2                 |                 Bessel function, second kind, order 3                 |

`I_n(z) = 1j ** (-n) * J_n(1j * z)` is the Bessel function of the first kind, rotated by 90 degrees.

|                                   <img src="https://nschloe.github.io/cplot/bessel-i1.png" width="70%">                                    | <img src="https://nschloe.github.io/cplot/bessel-i2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/bessel-i3.png" width="70%"> |
| :----------------------------------------------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------: | :-------------------------------------------------------------------: |
| [Modified Bessel function](https://en.wikipedia.org/wiki/Bessel_function#Modified_Bessel_functions:_I%CE%B1,_K%CE%B1), first kind, order 1 |             Modified Bessel function, first kind, order 2             |             Modified Bessel function, first kind, order 3             |

| <img src="https://nschloe.github.io/cplot/bessel-k1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/bessel-k2.png" width="70%"> | <img src="https://nschloe.github.io/cplot/bessel-k3.png" width="70%"> |
| :-------------------------------------------------------------------: | :-------------------------------------------------------------------: | :-------------------------------------------------------------------: |
|            Modified Bessel function, second kind, order 1             |            Modified Bessel function, second kind, order 2             |            Modified Bessel function, second kind, order 3             |

| <img src="https://nschloe.github.io/cplot/hankel1a.png" width="70%"> | <img src="https://nschloe.github.io/cplot/hankel1b.png" width="70%"> | <img src="https://nschloe.github.io/cplot/hankel2.png" width="70%"> |
| :------------------------------------------------------------------: | :------------------------------------------------------------------: | :-----------------------------------------------------------------: |
|                Hankel function of first kind (n=1.0)                 |                Hankel function of first kind (n=3.1)                 |               Hankel function of second kind (n=1.0)                |

| <img src="https://nschloe.github.io/cplot/airy-ai.png" width="70%"> | <img src="https://nschloe.github.io/cplot/airy-bi.png" width="70%"> |  <img src="https://nschloe.github.io/cplot/airye-ai.png" width="70%">   |
| :-----------------------------------------------------------------: | :-----------------------------------------------------------------: | :---------------------------------------------------------------------: |
|   [Airy function Ai](https://en.wikipedia.org/wiki/Airy_function)   |          [Bi](https://en.wikipedia.org/wiki/Airy_function)          | [Exponentially scaled eAi](https://en.wikipedia.org/wiki/Airy_function) |

₀F₁ and ₁F₁ are entire; ₂F₁ has a branch cut along [1, ∞).

|                      <img src="https://nschloe.github.io/cplot/hyp0f1.png" width="70%">                      |                       <img src="https://nschloe.github.io/cplot/hyp1f1.png" width="70%">                       |             <img src="https://nschloe.github.io/cplot/hyp2f1.png" width="70%">              |
| :----------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------: |
| [Hypergeometric function](https://en.wikipedia.org/wiki/Generalized_hypergeometric_function) `0F1(; 1/2; z)` | [Confluent hypergeometric](https://en.wikipedia.org/wiki/Confluent_hypergeometric_function) `1F1(1/3; 1/2; z)` | [Hypergeometric](https://en.wikipedia.org/wiki/Hypergeometric_function) `2F1(3, 4; 3/2; z)` |

`E_a(z) = sum(z ** k / gamma(a * k + 1))` interpolates between `1 / (1 - z)` (a = 0), `exp(z)` (a = 1), and `cosh(sqrt(z))` (a = 2). `E_0.5(z) = exp(z ** 2) * erfc(-z)`.

|      <img src="https://nschloe.github.io/cplot/mittag-leffler-05.png" width="70%">       | <img src="https://nschloe.github.io/cplot/mittag-leffler-075.png" width="70%"> | <img src="https://nschloe.github.io/cplot/mittag-leffler-15.png" width="70%"> |
| :--------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------: | :---------------------------------------------------------------------------: |
| [Mittag-Leffler function](https://en.wikipedia.org/wiki/Mittag-Leffler_function) `E_0.5` |                            Mittag-Leffler `E_0.75`                             |                            Mittag-Leffler `E_1.5`                             |

The substitutions behind [double-exponential quadrature](https://en.wikipedia.org/wiki/Tanh-sinh_quadrature).

| <img src="https://nschloe.github.io/cplot/tanh-sinh.png" width="70%"> | <img src="https://nschloe.github.io/cplot/sinh-sinh.png" width="70%"> | <img src="https://nschloe.github.io/cplot/exp-sinh.png" width="70%"> |
| :-------------------------------------------------------------------: | :-------------------------------------------------------------------: | :------------------------------------------------------------------: |
|                       `tanh(pi / 2 * sinh(z))`                        |                       `sinh(pi / 2 * sinh(z))`                        |                       `exp(pi / 2 * sinh(z))`                        |

[Natural boundaries](https://en.wikipedia.org/wiki/Analytic_continuation#Natural_boundary): These power series converge in the unit disk, but cannot be continued beyond it.

| <img src="https://nschloe.github.io/cplot/euler-function.png" width="70%"> |         <img src="https://nschloe.github.io/cplot/lacunary-2k.png" width="70%">         | <img src="https://nschloe.github.io/cplot/lacunary-kfact.png" width="70%"> |
| :------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------: | :------------------------------------------------------------------------: |
|       [Euler function](https://en.wikipedia.org/wiki/Euler_function)       | [Lacunary series](https://en.wikipedia.org/wiki/Lacunary_function) `sum(z ** (2 ** k))` |                       Lacunary series `sum(z ** k!)`                       |

| <img src="https://nschloe.github.io/cplot/lambert-1.png" width="70%">  | <img src="https://nschloe.github.io/cplot/lambert-von-mangoldt.png" width="70%"> | <img src="https://nschloe.github.io/cplot/lambert-liouville.png" width="70%"> |
| :--------------------------------------------------------------------: | :------------------------------------------------------------------------------: | :---------------------------------------------------------------------------: |
| [Lambert series](https://en.wikipedia.org/wiki/Lambert_series) with 1s |                  Lambert series with von-Mangoldt-coefficients                   |                  Lambert series with Liouville-coefficients                   |

Modular forms as functions of the nome `q = exp(2j * pi * tau)` in the unit disk, with `Δ = (E4 ** 3 - E6 ** 2) / 1728`.

| <img src="https://nschloe.github.io/cplot/eisenstein-e4.png" width="70%"> | <img src="https://nschloe.github.io/cplot/eisenstein-e6.png" width="70%"> | <img src="https://nschloe.github.io/cplot/modular-discriminant.png" width="70%"> |
| :-----------------------------------------------------------------------: | :-----------------------------------------------------------------------: | :------------------------------------------------------------------------------: |
|  [Eisenstein series](https://en.wikipedia.org/wiki/Eisenstein_series) E₄  |                           Eisenstein series E₆                            |   [Modular discriminant](https://en.wikipedia.org/wiki/Modular_discriminant) Δ   |

Modular functions of τ in the upper half-plane.

|   <img src="https://nschloe.github.io/cplot/dedekind-eta.png" width="70%">   | <img src="https://nschloe.github.io/cplot/kleinj.png" width="70%"> |    <img src="https://nschloe.github.io/cplot/modular-lambda.png" width="70%">    |
| :--------------------------------------------------------------------------: | :----------------------------------------------------------------: | :------------------------------------------------------------------------------: |
| [Dedekind eta function](https://en.wikipedia.org/wiki/Dedekind_eta_function) | [Klein's _j_-invariant](https://en.wikipedia.org/wiki/J-invariant) | [Modular lambda function](https://en.wikipedia.org/wiki/Modular_lambda_function) |

Iteration: 10 [Newton steps](https://en.wikipedia.org/wiki/Newton_fractal) for `z ** 3 - 1`; 8 iterations of `z ** 2 + c`, as a function of the starting point ([Julia](https://en.wikipedia.org/wiki/Julia_set), `c = -0.8 + 0.156j`) and of `c` ([Mandelbrot](https://en.wikipedia.org/wiki/Mandelbrot_set), starting at 0).

| <img src="https://nschloe.github.io/cplot/newton-z3-1.png" width="70%"> | <img src="https://nschloe.github.io/cplot/julia.png" width="70%"> | <img src="https://nschloe.github.io/cplot/mandelbrot.png" width="70%"> |
| :---------------------------------------------------------------------: | :---------------------------------------------------------------: | :--------------------------------------------------------------------: |
|                    Newton's method for `z ** 3 - 1`                     |                             Julia set                             |                             Mandelbrot set                             |

</details>

### Similar projects and further reading

- [Tristan Needham, _Visual Complex
  Analysis_, 1997](https://umv.science.upjs.sk/hutnik/NeedhamVCA.pdf)
- [François Labelle, _A Gallery of Complex
  Functions_, 2002](http://wismuth.com/complex/gallery.html)
- [Douglas Arnold and Jonathan Rogness, _Möbius transformations
  revealed_, 2008](https://youtu.be/0z1fIsUNhO4)
- [Konstantin Poelke and Konrad Polthier, _Lifted Domain Coloring_,
  2009](https://doi.org/10.1111/j.1467-8659.2009.01479.x)
- [Elias Wegert and Gunter Semmler, _Phase Plots of Complex Functions:
  a Journey in Illustration_, 2011](https://www.ams.org/notices/201106/rtx110600768p.pdf)
- [Elias Wegert,
  Calendars _Complex Beauties_, 2011-](https://tu-freiberg.de/en/fakult1/ana/institute/institute-of-applied-analysis/organisation/complex-beauties)
- [Elias Wegert, _Visual Complex
  Functions_, 2012](https://www.springer.com/gp/book/9783034801799)
- [empet, _Visualizing complex-valued functions with Matplotlib and Mayavi, Domain coloring method_, 2014](https://nbviewer.org/github/empet/Math/blob/master/DomainColoring.ipynb)
- [John D. Cook, _Visualizing complex
  functions_, 2017](https://www.johndcook.com/blog/2017/11/09/visualizing-complex-functions/)
- [endolith, _complex-colormap_, 2017](https://github.com/endolith/complex_colormap)
- [Anthony Hernandez, _dcolor_, 2017](https://github.com/hernanat/dcolor)
- [Juan Carlos Ponce Campuzano, _DC
  gallery_, 2018](https://www.dynamicmath.xyz/domain-coloring/dcgallery.html)
- [3Blue1Brown, _Winding numbers and domain coloring_, 2018](https://youtu.be/b7FxPsqfkOY)
- [Ricky Reusser, _Domain Coloring with Adaptive
  Contouring_, 2019](https://observablehq.com/@rreusser/adaptive-domain-coloring)
- [Ricky Reusser, _Locally Scaled Domain Coloring, Part 1: Contour
  Plots_, 2020](https://observablehq.com/@rreusser/locally-scaled-domain-coloring-part-1-contour-plots)
- [David Lowry-Duda, _Visualizing modular forms_, 2020](https://arxiv.org/abs/2002.05234)

### License

This software is published under the [GPL-3.0 license](LICENSE). In cases where the
constraints of the GPL prevent you from using this software, feel free contact the
author.
