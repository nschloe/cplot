import math
import multiprocessing
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipyx as spx
from mpmath import fp
from mpmath.libmp import NoConvergence
from scipy.special import (
    airy,
    airye,
    dawsn,
    digamma,
    ellipj,
    erf,
    eval_laguerre,
    exp1,
    expi,
    fresnel,
    gamma,
    gammaln,
    hankel1,
    hankel2,
    hyp0f1,
    hyp1f1,
    hyp2f1,
    iv,
    jn,
    jv,
    kv,
    lambertw,
    loggamma,
    shichi,
    sici,
    wofz,
    wrightomega,
    yv,
)
from scipy.special import zeta as _scipy_zeta

import cplot

# non-interactive backend; X11 backends don't survive the fork() below
matplotlib.use("agg")

# gray to improve visibility on github's dark background
_gray = "#969696"
style = {
    "text.color": _gray,
    "axes.labelcolor": _gray,
    "axes.edgecolor": _gray,
    "xtick.color": _gray,
    "ytick.color": _gray,
}
plt.style.use(style)

# Optionally only render the given gallery files, e.g.,
#   python tests/generate-readme-figures.py zeta.png gamma.png
only = set(sys.argv[1:])

plot_dir = Path(__file__).resolve().parent / ".." / "plots"
plot_dir.mkdir(exist_ok=True)


def _wrap(fun: Callable) -> Callable:
    def wrapped_fun(z):
        z = np.asarray(z)
        z_shape = z.shape
        out = []
        for val in z.flatten():
            try:
                out.append(complex(fun(complex(val))))
            except (ValueError, ZeroDivisionError, OverflowError, NoConvergence):
                out.append(np.nan)
        return np.array(out).reshape(z_shape)

    return wrapped_fun


def _fp_zeta(s, a):
    try:
        return fp.zeta(complex(s), a)
    except Exception:
        return np.nan


def hurwitz_zeta(s, a):
    s = np.asarray(s)

    # fp.zeta(s, a) with non-integer a is badly inaccurate far in the left
    # half-plane. For rational a = m/n in (0, 1), use Hurwitz's formula there,
    #
    #   zeta(1-s, m/n) =
    #     2 Gamma(s) / (2 pi n)^s * sum_{k=1}^n cos(pi s/2 - 2 pi k m/n) zeta(s, k/n),
    #
    # which only needs zeta(., k/n) in the right half-plane.
    frac = Fraction(a).limit_denominator(100)
    reflect = 0 < frac < 1 and math.isclose(float(frac), a, rel_tol=0, abs_tol=1e-14)
    m, n = frac.numerator, frac.denominator

    out = []
    for val in s.flatten():
        if not reflect or val.real >= 0.5:
            out.append(_fp_zeta(val, a))
            continue
        t = complex(1 - val)
        acc = sum(
            np.cos(np.pi * t / 2 - 2 * np.pi * k * m / n) * _fp_zeta(t, k / n)
            for k in range(1, n + 1)
        )
        out.append(2 * np.exp(loggamma(t) - t * np.log(2 * np.pi * n)) * acc)

    return np.reshape(out, s.shape)


def gudermannian(z):
    return 2 * np.arctan(np.tanh(0.5 * z))


def gudermannian_inv(z):
    return 2 * np.arctanh(np.tan(0.5 * z))


def hurwitz_zeta_a(s, a):
    """
    Like hurwitz_zeta(), but with the vectorization in the second component.
    """
    a = np.asarray(a)

    out = []
    for val in a.flatten():
        try:
            val = fp.zeta(s, complex(val))
        except Exception:
            val = np.nan
        out.append(val)

    return np.reshape(out, a.shape)


def zeta(z):
    return hurwitz_zeta(z, 1)


def polygamma(z, n):
    """
    Polygamma function for complex arguments
    """
    return (-1) ** (n + 1) * math.factorial(n) * hurwitz_zeta_a(n + 1, z)


def riemann_xi(z):
    # https://en.wikipedia.org/wiki/Riemann_Xi_function
    return 0.5 * z * (z - 1) * np.pi ** (-z / 2) * gamma(z / 2) * zeta(z)


def dirichlet_eta(z):
    """
    https://en.wikipedia.org/wiki/Dirichlet_eta_function

    Also called the _alternating zeta function_.
    """
    return (1 - 2 ** (1 - z)) * zeta(z)


def f(z):
    return (z**2 - 1) * (z - 2 - 1j) ** 2 / (z**2 + 2 + 2j)


def lambert_1(z, n=100):
    zn = z.copy()
    s = np.zeros_like(z)
    for _ in range(n):
        s += zn / (1 - zn)
        zn *= z

    s[np.abs(z) > 1] = np.nan
    return s


def lambert_phi(z):
    return z / (1 - z) ** 2


def lambert_von_mangoldt(z, n=1000):
    zn = z.copy()
    s = np.zeros_like(z)
    for _ in range(n):
        s += np.log(n) * zn
        zn *= z

    s[np.abs(z) > 1] = np.nan
    return s


def lambert_liouville(z, n=30):
    zk2 = z.copy()
    s = np.zeros_like(z)
    for k in range(n):
        s += zk2
        # zk2 = z ** (k ** 2)
        zk2 *= z ** (2 * k + 1)

    s[np.abs(z) > 1] = np.nan
    return s


# https://en.wikipedia.org/wiki/Euler_function
def euler_function(z, n=1000):
    out = np.ones_like(z)
    zk = z.copy()
    for _ in range(n):
        out *= 1 - zk
        zk *= z

    # Explicitly set some values to nan. This avoids contour artifacts near the
    # boundary.
    out[np.abs(zk) > 1] = np.nan
    return out


def bernoulli(z):
    """
    (11) in https://luschny.de/math/zeta/The-Bernoulli-Manifesto.html
    """
    return -z * zeta(1 - z)


def _odd_real_dirichlet_l(z, q):
    """
    L-function of the real primitive odd character mod q (q = 3, 4),

      L(z) = q^(-z) * (hurwitz_zeta(z, 1/q) - hurwitz_zeta(z, 1 - 1/q)).

    fp.zeta(z, a) with non-integer a is badly inaccurate far in the left half-plane,
    so for Re(z) < 1/2 use the functional equation Lambda(z) = Lambda(1 - z) with
    Lambda(z) = (q/pi)^((z+1)/2) * Gamma((z+1)/2) * L(z).
    """
    z = np.asarray(z, dtype=complex)

    def lser(z):
        return q ** (-z) * (hurwitz_zeta(z, 1 / q) - hurwitz_zeta(z, 1 - 1 / q))

    out = np.empty_like(z)
    right = z.real >= 0.5
    out[right] = lser(z[right])
    zl = z[~right]
    out[~right] = (
        (q / np.pi) ** (0.5 - zl)
        * np.exp(loggamma(1 - zl / 2) - loggamma((1 + zl) / 2))
        * lser(1 - zl)
    )
    return out


def dirichlet_beta(z):
    """
    https://en.wikipedia.org/wiki/Dirichlet_beta_function

    Dirichlet L-function of the nontrivial character mod 4.
    """
    return _odd_real_dirichlet_l(z, 4)


def dirichlet_l3(z):
    """
    Dirichlet L-function of the nontrivial character mod 3.
    """
    return _odd_real_dirichlet_l(z, 3)


def inside_unit_disk(fun: Callable) -> Callable:
    """Evaluate fun only inside the unit disk; nan outside."""

    def wrapped(z):
        out = np.full(z.shape, np.nan, dtype=complex)
        mask = np.abs(z) < 1
        out[mask] = fun(z[mask])
        return out

    return wrapped


def lacunary_2k(z):
    # https://en.wikipedia.org/wiki/Lacunary_function
    return sum(z ** (2**k) for k in range(20))


def lacunary_kfact(z):
    return sum(z ** math.factorial(k) for k in range(1, 9))


def blaschke(z):
    # https://en.wikipedia.org/wiki/Blaschke_product
    out = np.ones_like(z)
    for a in [0.0, 0.5, -0.3 + 0.6j, -0.4 - 0.5j, 0.7j * np.exp(0.3j)]:
        out *= (z - a) / (1 - np.conj(a) * z)
    return out


def _divisor_sum(k: int, n: int) -> int:
    return sum(d**k for d in range(1, n + 1) if n % d == 0)


def eisenstein(k: int, c: float, num_terms: int = 150) -> Callable:
    """
    Eisenstein series E_k = 1 + c * sum sigma_{k-1}(n) q^n as a function of the nome q
    https://en.wikipedia.org/wiki/Eisenstein_series
    """
    sigma = [_divisor_sum(k - 1, n) for n in range(1, num_terms + 1)]

    def fun(q):
        out = np.ones_like(q)
        qn = np.ones_like(q)
        for s in sigma:
            qn = qn * q
            out += c * s * qn
        return out

    return fun


def modular_discriminant(q, num_terms: int = 150):
    # https://en.wikipedia.org/wiki/Modular_discriminant
    out = q.copy()
    qn = np.ones_like(q)
    for _ in range(num_terms):
        qn = qn * q
        out *= (1 - qn) ** 24
    return out


def pearcey(x, y, num_nodes: int = 1000):
    """
    Pearcey integral Pe(x, y) = int exp(i (t^4 + x t^2 + y t)) dt for real x, y,
    https://en.wikipedia.org/wiki/Pearcey_integral. Trapezoidal rule on the contour
    t = s + i delta(s), delta = 0.6 tanh(phi'(s) / 6), on which the integrand stays
    bounded by about 1 and decays like exp(-2.4 |s|^3).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    s, ds = np.linspace(-4.5, 4.5, num_nodes, retstep=True)
    out = np.empty(np.broadcast(x, y).shape, dtype=complex)
    xf = np.broadcast_to(x, out.shape).ravel()
    yf = np.broadcast_to(y, out.shape).ravel()
    of = out.reshape(-1)
    chunk = 4096
    for k in range(0, of.size, chunk):
        xx = xf[k : k + chunk, None]
        yy = yf[k : k + chunk, None]
        th = np.tanh((4 * s**3 + 2 * xx * s + yy) / 6)
        t = s + 0.6j * th
        dt = 1 + 0.1j * (12 * s**2 + 2 * xx) * (1 - th**2)
        t2 = t * t
        integrand = np.exp(1j * (t2 * t2 + xx * t2 + yy * t)) * dt
        of[k : k + chunk] = ds * np.sum(integrand, axis=1)
    return out


def petersson_weighted(f_q, weight: float) -> Callable:
    """
    For a modular form F of the given weight for SL(2, Z), given as a function f_q of
    the nome q = exp(2 pi i tau), return tau -> F(tau) * Im(tau)^(weight / 2). The
    factor leaves the argument alone and makes the modulus SL(2, Z)-invariant (the
    Petersson norm), so the plot shows the same lightness on every copy of the
    fundamental domain. F is evaluated after moving tau into the fundamental domain,
    using F(tau + 1) = F(tau), F(-1/tau) = tau^weight F(tau).
    """

    def fun(tau):
        tau = np.asarray(tau, dtype=complex)
        out = np.full(tau.shape, np.nan, dtype=complex)
        ok = tau.imag > 0
        t = tau[ok]
        factor = np.ones_like(t)
        with np.errstate(all="ignore"):
            for _ in range(200):
                t -= np.round(t.real)
                flip = np.abs(t) < 1
                if not flip.any():
                    break
                factor[flip] *= t[flip] ** (-weight)
                t[flip] = -1 / t[flip]
            else:
                factor[np.abs(t) < 1] = np.nan
            out[ok] = (
                factor * f_q(np.exp(2j * np.pi * t)) * tau[ok].imag ** (weight / 2)
            )
        return out

    return fun


def eisenstein_g_q(k: int, num_terms: int = 10) -> Callable:
    """
    G_2k = 2 zeta(2k) (1 + 2 / zeta(1 - 2k) sum n^(2k-1) q^n / (1 - q^n)) as a
    function of the nome q = exp(2 pi i tau)
    """

    def fun(q):
        n = np.arange(1, num_terms + 1)[:, None]
        s = (n ** (2 * k - 1) * q**n / (1 - q**n)).sum(axis=0)
        return 2 * _scipy_zeta(2 * k) * (1 + 2 / _scipy_zeta(1 - 2 * k) * s)

    return fun


def discriminant_q(q, num_terms: int = 10):
    # Delta / (2 pi)^12 = q prod (1 - q^n)^24, divided by its Petersson norm
    n = np.arange(1, num_terms + 1)[:, None]
    return q * np.prod((1 - q**n) ** 24, axis=0) / np.sqrt(1.035362056804321e-06)


def on_nome_disk(fun_tau: Callable) -> Callable:
    """q -> fun_tau(tau) with q = exp(2 pi i tau), inside the unit disk only."""

    def fun(q):
        q = np.asarray(q, dtype=complex)
        out = np.full(q.shape, np.nan, dtype=complex)
        inside = (np.abs(q) < 1) & (q != 0)
        out[inside] = fun_tau(np.log(q[inside]) / (2j * np.pi))
        return out

    return fun


def modular_lambda(tau):
    # https://en.wikipedia.org/wiki/Modular_lambda_function
    def fun(t):
        q = fp.exp(1j * fp.pi * t)
        return (fp.jtheta(2, 0, q) / fp.jtheta(3, 0, q)) ** 4

    return _wrap(fun)(tau)


def exp_taylor_szego(z, n: int = 30):
    """
    n-th Taylor polynomial of exp, evaluated at n*z and divided by exp(n*z). Its zeros
    approach the Szegő curve |z exp(1 - z)| = 1.
    https://en.wikipedia.org/wiki/Szeg%C5%91_limit_theorems
    """
    w = n * z
    out = np.zeros_like(w)
    term = np.ones_like(w)
    for k in range(n + 1):
        out += term
        term = term * w / (k + 1)
    return out * np.exp(-w)


def pade_exp(z, m: int = 5):
    # [m/m] Padé approximant of exp
    # https://en.wikipedia.org/wiki/Pad%C3%A9_table#Exponential_function
    c = [
        math.factorial(2 * m - k)
        * math.factorial(m)
        / math.factorial(k)
        / math.factorial(m - k)
        for k in range(m + 1)
    ]
    p = np.polynomial.polynomial.polyval(z, c)
    q = np.polynomial.polynomial.polyval(-z, c)
    return p / q


_kac_coefficients = np.random.default_rng(0).standard_normal(51)


def kac_polynomial(z):
    # https://en.wikipedia.org/wiki/Kac_polynomial
    return np.polynomial.polynomial.polyval(z, _kac_coefficients)


def newton_z3m1(z, num_steps: int = 10):
    # https://en.wikipedia.org/wiki/Newton_fractal
    for _ in range(num_steps):
        z = z - (z**3 - 1) / (3 * z**2)
    return z


def julia(z, c=-0.8 + 0.156j, num_steps: int = 8):
    # https://en.wikipedia.org/wiki/Julia_set
    for _ in range(num_steps):
        z = z**2 + c
    return z


def mandelbrot(c, num_steps: int = 8):
    # https://en.wikipedia.org/wiki/Mandelbrot_set
    z = np.zeros_like(c)
    for _ in range(num_steps):
        z = z**2 + c
    return z


def _jacobi_complex(z, m: float):
    """
    sn, cn, dn for complex arguments via the addition theorem, see
    Abramowitz-Stegun, 16.21.
    """
    s, c, d, _ = ellipj(z.real, m)
    s1, c1, d1, _ = ellipj(z.imag, 1 - m)
    den = c1**2 + m * s**2 * s1**2
    sn = (s * d1 + 1j * c * d * s1 * c1) / den
    cn = (c * c1 - 1j * s * d * s1 * d1) / den
    dn = (d * c1 * d1 - 1j * m * s * c * s1) / den
    return sn, cn, dn


def weierstrass_p(z, m: float):
    """
    Weierstrass ℘ with e1 - e3 = 1, ℘(z) = 1/sn(z, m)^2 - (1 + m)/3
    https://en.wikipedia.org/wiki/Weierstrass_elliptic_function
    """
    sn, _, _ = _jacobi_complex(z, m)
    return 1 / sn**2 - (1 + m) / 3


def weierstrass_p_prime(z, m: float):
    sn, cn, dn = _jacobi_complex(z, m)
    return -2 * cn * dn / sn**3


def mittag_leffler(z, alpha: float, num_terms: int = 300):
    # https://en.wikipedia.org/wiki/Mittag-Leffler_function
    logz = np.log(z)
    out = np.ones_like(z)
    for k in range(1, num_terms):
        out += np.exp(k * logz - gammaln(alpha * k + 1))
    return out


# Functions from the calendars _Complex Beauties_ (E. Wegert et al., 2011-2024)
# https://blogs.hrz.tu-freiberg.de/mathekalender/english/


def iterate(f: Callable, num_steps: int) -> Callable:
    def fun(z):
        for _ in range(num_steps):
            z = f(z)
        return z

    return fun


def wilkinson(z):
    # Wilkinson's polynomial p(z) = (z - 1) * ... * (z - 20) with the coefficient of
    # z**19 perturbed by 2**-23, divided by p itself to keep the modulus moderate:
    # zeros are the perturbed roots, poles the original ones
    # https://en.wikipedia.org/wiki/Wilkinson%27s_polynomial
    p = np.ones_like(z)
    for k in range(1, 21):
        p *= z - k
    return 1 - 2.0**-23 * z**19 / p


def adams_moulton_error(z):
    # rho(z) / sigma(z) - log(z) for the 4-step Adams-Moulton method; the zero of order
    # 6 at z = 1 reflects the order of the method
    rho = z**4 - z**3
    sigma = (251 * z**4 + 646 * z**3 - 264 * z**2 + 106 * z - 19) / 720
    return rho / sigma - np.log(z)


def chebyshev_interpolation_error(z):
    # exp(-z**3) minus its polynomial interpolant at the zeros of T_6
    c = np.polynomial.chebyshev.chebinterpolate(lambda x: np.exp(-(x**3)), 5)
    return np.exp(-(z**3)) - np.polynomial.chebyshev.chebval(z, c)


def runge_rational(z, n: int = 20):
    # zeros and poles interlaced on the unit circle; approximates a constant inside
    out = np.ones_like(z)
    for k in range(1, n + 1):
        a = np.exp(2j * np.pi * (k + 0.625) / n)
        b = np.exp(2j * np.pi * k / n)
        out *= (a - z) / (b - z)
    return out


def butterworth(z, n: int = 17, omega0: float = 3.0):
    # https://en.wikipedia.org/wiki/Butterworth_filter
    out = np.full_like(z, omega0**n)
    for k in range(1, n + 1):
        out /= z - 1j * omega0 * np.exp(1j * np.pi * (2 * k - 1) / (2 * n))
    return out


def rogers_ramanujan(z, n: int = 401):
    # 1 + z / (1 + z**2 / (1 + z**3 / (1 + ...)))
    # https://en.wikipedia.org/wiki/Rogers%E2%80%93Ramanujan_continued_fraction
    t = np.ones_like(z)
    for k in range(n, 0, -1):
        t = 1 + z**k / t
    return t


def tanh_continued_fraction(z, n: int = 10):
    # z / (1 + z**2 / (3 + z**2 / (5 + ...))), Lambert's continued fraction for tanh
    z2 = z**2
    t = np.full_like(z, 2 * n - 1)
    for k in range(n - 2, -1, -1):
        t = 2 * k + 1 + z2 / t
    return z / t


def kapteyn(z, n: int = 50, mean_anomaly: float = 0.1):
    # sum(2 / k * J_k(k * z) * sin(k * M)) solves Kepler's equation E - z sin(E) = M
    # https://en.wikipedia.org/wiki/Kapteyn_series
    return sum(2 / k * jv(k, k * z) * np.sin(k * mean_anomaly) for k in range(1, n + 1))


def _moebius_mu(n: int) -> np.ndarray:
    mu = np.ones(n + 1, dtype=int)
    is_prime = np.ones(n + 1, dtype=bool)
    for p in range(2, n + 1):
        if is_prime[p]:
            is_prime[2 * p :: p] = False
            mu[p::p] *= -1
            mu[p * p :: p * p] = 0
    return mu


def riesz(z, n: int = 1000):
    # z * sum(mu(k) / k**2 * exp(-z / k**2)); the Riemann hypothesis is equivalent to
    # riesz(x) = O(x ** (1/4 + eps)) on the positive real axis
    # https://en.wikipedia.org/wiki/Riesz_function
    mu = _moebius_mu(n)
    s = np.full_like(z, 6 / np.pi**2)
    for k in range(1, n + 1):
        if mu[k] != 0:
            s += mu[k] / k**2 * np.expm1(-z / k**2)
    return z * s


def frostman(z, a: float = 0.727):
    # Möbius transform of the singular inner function exp((-1 + i z) / (1 + i z)): an
    # infinite Blaschke product whose zeros accumulate at z = i
    w = np.exp((-1 + 1j * z) / (1 + 1j * z))
    return (a - w) / (1 - a * w)


def collatz(z):
    # interpolates n -> n / 2 (n even), n -> 3n + 1 (n odd)
    # https://en.wikipedia.org/wiki/Collatz_conjecture
    return (2 + 7 * z - (2 + 5 * z) * np.cos(np.pi * z)) / 4


def siegel(z, num_steps: int = 200):
    # 200 iterations of z**2 + c * z with the golden mean rotation number, minus z
    # https://en.wikipedia.org/wiki/Siegel_disc
    c = np.exp(1j * np.pi * (np.sqrt(5) - 1))
    z0 = z
    for _ in range(num_steps):
        z = z**2 + c * z
        z[np.abs(z) > 1.0e10] = np.nan
    return z - z0


def newton_z5m1_error(z, num_steps: int = 5):
    # error of 5 Newton steps for z**5 - 1 = 0 against the root 1; zero of order 32
    for _ in range(num_steps):
        z = z - (z**5 - 1) / (5 * z**4)
    return z - 1


if not only:
    # First function from the SIAM-100-digit challenge
    # <https://en.wikipedia.org/wiki/Hundred-dollar,_Hundred-digit_Challenge_problems>
    cplot.plot(
        lambda z: np.cos(np.log(z) / z) / z,
        (-1, 1),
        (-1, 1),
        abs_step_factor=10.0,
    )
    # fig.savefig: plt.savefig redraws (and thus re-evaluates f) after saving
    plt.gcf().savefig(plot_dir / "siam.png", transparent=True, bbox_inches="tight")
    plt.clf()

    n = 400
    # only the absolute value: no colors
    cplot.plot(
        lambda z: np.sin(z**3) / z,
        (-2, 2),
        (-2, 2),
        saturation_adjustment=0.0,
        add_colorbars=(True, False),
    )
    plt.gcf().savefig(plot_dir / "sinz3z-abs.png", bbox_inches="tight")
    plt.clf()

    # only the argument (phase portrait): constant lightness
    p = cplot.Plotter((-2, 2, n), (-2, 2, n))
    rgb = cplot.get_srgb1(
        np.sin(p.Z**3) / p.Z, abs_scaling=lambda r: np.full_like(r, 0.5)
    )
    plt.imshow(rgb, extent=p.extent, origin="lower")
    plt.xlabel("Re")
    plt.ylabel("Im", rotation="horizontal", labelpad=10)
    plt.gcf().savefig(plot_dir / "sinz3z-arg.png", bbox_inches="tight")
    plt.clf()

    cplot.plot(
        lambda z: np.sin(z**3) / z,
        (-2, 2),
        (-2, 2),
        num_arg_steps=8,
        abs_step_factor=2,
    )
    plt.gcf().savefig(
        plot_dir / "sinz3z-steps.png", transparent=True, bbox_inches="tight"
    )
    plt.clf()

    cplot.plot(lambda z: np.sin(z**3) / z, (-2, 2), (-2, 2))
    plt.gcf().savefig(plot_dir / "sinz3z.png", transparent=True, bbox_inches="tight")
    plt.clf()


args = [
    #
    ("z1.png", lambda z: z**1, (-2, +2), (-2, +2)),
    ("z2.png", lambda z: z**2, (-2, +2), (-2, +2)),
    ("z3.png", lambda z: z**3, (-2, +2), (-2, +2)),
    #
    ("1z.png", lambda z: 1 / z, (-2.0, +2.0), (-2.0, +2.0)),
    ("1z2.png", lambda z: 1 / z**2, (-2.0, +2.0), (-2.0, +2.0)),
    ("1z3.png", lambda z: 1 / z**3, (-2.0, +2.0), (-2.0, +2.0)),
    # möbius
    ("moebius1.png", lambda z: (z + 1) / (z - 1), (-5, +5), (-5, +5)),
    (
        "moebius2.png",
        lambda z: (z + 1.5 - 0.5j) * (1.5 - 0.5j) / (z - 1.5 + 0.5j) * (-1.5 + 0.5j),
        (-5, +5),
        (-5, +5),
    ),
    (
        "moebius3.png",
        lambda z: (-1.0j * z) / (1.0j * z + 1.5 - 0.5j),
        (-5, +5),
        (-5, +5),
    ),
    #
    # roots of unity
    ("z6+1.png", lambda z: z**6 + 1, (-1.5, 1.5), (-1.5, 1.5)),
    ("z6-1.png", lambda z: z**6 - 1, (-1.5, 1.5), (-1.5, 1.5)),
    ("z-6+1.png", lambda z: z ** (-6) + 1, (-1.5, 1.5), (-1.5, 1.5)),
    #
    ("zz.png", lambda z: z**z, (-3, +3), (-3, +3)),
    ("1zz.png", lambda z: (1 / z) ** z, (-3, +3), (-3, +3)),
    ("z1z.png", lambda z: z ** (1 / z), (-3, +3), (-3, +3)),
    #
    ("root2.png", np.sqrt, (-2, +2), (-2, +2)),
    ("root3.png", lambda x: x ** (1 / 3), (-2, +2), (-2, +2)),
    ("root4.png", lambda x: x**0.25, (-2, +2), (-2, +2)),
    #
    ("log.png", np.log, (-2, +2), (-2, +2)),
    ("exp.png", np.exp, (-3, +3), (-3, +3)),
    ("exp2.png", np.exp2, (-3, +3), (-3, +3)),
    #
    # non-analytic functions
    ("re.png", np.real, (-2, +2), (-2, +2)),
    # ("abs.png", np.abs, (-2, +2), (-2, +2)),
    ("z-absz.png", lambda z: z / np.abs(z), (-2, +2), (-2, +2)),
    ("conj.png", np.conj, (-2, +2), (-2, +2)),
    #
    # essential singularities
    ("exp1z.png", lambda z: np.exp(1 / z), (-1, +1), (-1, +1)),
    ("zsin1z.png", lambda z: z * np.sin(1 / z), (-0.6, +0.6), (-0.6, +0.6)),
    ("cos1z.png", lambda z: np.cos(1 / z), (-0.6, +0.6), (-0.6, +0.6)),
    #
    ("exp-z2.png", lambda z: np.exp(-(z**2)), (-3, +3), (-3, +3)),
    ("11z2.png", lambda z: 1 / (1 + z**2), (-3, +3), (-3, +3)),
    ("erf.png", erf, (-3, +3), (-3, +3)),
    #
    ("exp1z1.png", lambda z: np.exp(1 / z) / (1 + np.exp(1 / z)), (-1, 1), (-1, 1)),
    #
    # generating function of fibonacci sequence
    ("fibonacci.png", lambda z: 1 / (1 - z * (1 + z)), (-5.0, +5.0), (-5.0, +5.0)),
    #
    ("fresnel-s.png", lambda z: fresnel(z)[0], (-4, +4), (-4, +4)),
    ("fresnel-c.png", lambda z: fresnel(z)[1], (-4, +4), (-4, +4)),
    ("faddeeva.png", wofz, (-4, +4), (-4, +4)),
    #
    ("sin.png", np.sin, (-5, +5), (-5, +5)),
    ("cos.png", np.cos, (-5, +5), (-5, +5)),
    ("tan.png", np.tan, (-5, +5), (-5, +5)),
    #
    ("sec.png", lambda z: 1 / np.cos(z), (-5, +5), (-5, +5)),
    ("csc.png", lambda z: 1 / np.sin(z), (-5, +5), (-5, +5)),
    ("cot.png", lambda z: 1 / np.tan(z), (-5, +5), (-5, +5)),
    #
    ("sinh.png", np.sinh, (-5, +5), (-5, +5)),
    ("cosh.png", np.cosh, (-5, +5), (-5, +5)),
    ("tanh.png", np.tanh, (-5, +5), (-5, +5)),
    #
    ("sech.png", lambda z: 1 / np.cosh(z), (-5, +5), (-5, +5)),
    ("csch.png", lambda z: 1 / np.sinh(z), (-5, +5), (-5, +5)),
    ("coth.png", lambda z: 1 / np.tanh(z), (-5, +5), (-5, +5)),
    #
    ("arcsin.png", np.arcsin, (-2, +2), (-2, +2)),
    ("arccos.png", np.arccos, (-2, +2), (-2, +2)),
    ("arctan.png", np.arctan, (-2, +2), (-2, +2)),
    #
    ("arcsinh.png", np.arcsinh, (-2, +2), (-2, +2)),
    ("arccosh.png", np.arccosh, (-2, +2), (-2, +2)),
    ("arctanh.png", np.arctanh, (-2, +2), (-2, +2)),
    #
    ("sinz-z.png", lambda z: np.sin(z) / z, (-7, +7), (-7, +7)),
    ("cosz-z.png", lambda z: np.cos(z) / z, (-7, +7), (-7, +7)),
    ("tanz-z.png", lambda z: np.tan(z) / z, (-7, +7), (-7, +7)),
    #
    ("si.png", lambda z: sici(z)[0], (-15, +15), (-15, +15)),
    ("ci.png", lambda z: sici(z)[1], (-15, +15), (-15, +15)),
    ("lambertw.png", lambertw, (-5, +5), (-5, +5)),
    #
    #
    ("gudermannian.png", gudermannian, (-10, 10), (-10, 10)),
    # ("gudermannian_inv.png", gudermannian_inv, (-2, 2), (-2, 2)),
    ("exp1.png", exp1, (-5, +5), (-5, +5)),
    ("expi.png", expi, (-15, +15), (-15, +15)),
    #
    ("zeta.png", zeta, (-30, +30), (-30, +30)),
    ("bernoulli.png", bernoulli, (-30, +30), (-30, +30)),
    ("dirichlet-eta.png", dirichlet_eta, (-30, +30), (-30, +30)),
    #
    ("hurwitz-zeta-1-3.png", lambda z: hurwitz_zeta(z, 1 / 3), (-10, +10), (-10, +10)),
    (
        "hurwitz-zeta-24-25.png",
        lambda z: hurwitz_zeta(z, 24 / 25),
        (-10, +10),
        (-10, +10),
    ),
    (
        "hurwitz-zeta-a-3-4i.png",
        lambda z: hurwitz_zeta_a(3 + 4j, z),
        (-10, +10),
        (-10, +10),
    ),
    #
    ("gamma.png", gamma, (-5, +5), (-5, +5)),
    ("reciprocal-gamma.png", lambda z: 1 / gamma(z), (-5, +5), (-5, +5)),
    ("loggamma.png", loggamma, (-5, +5), (-5, +5)),
    #
    ("digamma.png", digamma, (-5, +5), (-5, +5)),
    ("polygamma1.png", lambda z: polygamma(z, 1), (-5, +5), (-5, +5)),
    ("polygamma2.png", lambda z: polygamma(z, 2), (-5, +5), (-5, +5)),
    #
    #
    ("riemann-xi.png", riemann_xi, (-20, +20), (-20, +20)),
    ("riemann-siegel-z.png", _wrap(fp.siegelz), (-20, +20), (-20, +20)),
    ("riemann-siegel-theta.png", _wrap(fp.siegeltheta), (-20, +20), (-20, +20)),
    #
    # jacobi elliptic functions
    ("ellipj-sn-06.png", lambda z: spx.ellipj(z, 0.6)[0], (-6, +6), (-6, +6)),
    ("ellipj-cn-06.png", lambda z: spx.ellipj(z, 0.6)[1], (-6, +6), (-6, +6)),
    ("ellipj-dn-06.png", lambda z: spx.ellipj(z, 0.6)[2], (-6, +6), (-6, +6)),
    # jacobi theta
    (
        "jtheta1.png",
        _wrap(lambda z: fp.jtheta(1, z, complex(0.1 * np.exp(0.1j * np.pi)))),
        (-8, +8),
        (-8, +8),
    ),
    (
        "jtheta2.png",
        _wrap(lambda z: fp.jtheta(2, z, complex(0.1 * np.exp(0.1j * np.pi)))),
        (-8, +8),
        (-8, +8),
    ),
    (
        "jtheta3.png",
        _wrap(lambda z: fp.jtheta(3, z, complex(0.1 * np.exp(0.1j * np.pi)))),
        (-8, +8),
        (-8, +8),
    ),
    #
    # bessel, first kind
    ("bessel1-1.png", lambda z: jn(1, z), (-9, +9), (-9, +9)),
    ("bessel1-2.png", lambda z: jn(2, z), (-9, +9), (-9, +9)),
    ("bessel1-3.png", lambda z: jn(3, z), (-9, +9), (-9, +9)),
    # bessel, second kind
    ("bessel2-1.png", lambda z: yv(1, z), (-9, +9), (-9, +9)),
    ("bessel2-2.png", lambda z: yv(2, z), (-9, +9), (-9, +9)),
    ("bessel2-3.png", lambda z: yv(3, z), (-9, +9), (-9, +9)),
    #
    # airy functions
    ("airy-ai.png", lambda z: airy(z)[0], (-6, +6), (-6, +6)),
    ("airy-bi.png", lambda z: airy(z)[2], (-6, +6), (-6, +6)),
    ("airye-ai.png", lambda z: airye(z)[0], (-6, +6), (-6, +6)),
    ("airy-ai-prime.png", lambda z: airy(z)[1], (-6, +6), (-6, +6)),
    ("airy-bi-prime.png", lambda z: airy(z)[3], (-6, +6), (-6, +6)),
    # Pe(x, y) with y on the horizontal and x on the vertical axis
    ("pearcey.png", lambda z: pearcey(z.imag, z.real), (-10, +10), (-16, +4)),
    #
    ("wright-omega.png", wrightomega, (-6, +6), (-6, +6)),
    ("bessel-clifford-0.png", lambda z: hyp0f1(1, z), (-30, +30), (-30, +30)),
    (
        "ellipj-sc-06.png",
        lambda z: spx.ellipj(z, 0.6)[0] / spx.ellipj(z, 0.6)[1],
        (-6, +6),
        (-6, +6),
    ),
    #
    (
        "tanh-sinh.png",
        lambda z: np.tanh(np.pi / 2 * np.sinh(z)),
        (-2.5, +2.5),
        (-2.5, +2.5),
    ),
    (
        "sinh-sinh.png",
        lambda z: np.sinh(np.pi / 2 * np.sinh(z)),
        (-2.5, +2.5),
        (-2.5, +2.5),
    ),
    (
        "exp-sinh.png",
        lambda z: np.exp(np.pi / 2 * np.sinh(z)),
        (-2.5, +2.5),
        (-2.5, +2.5),
    ),
    #
    # modular forms
    ("kleinj.png", _wrap(fp.kleinj), (-2.0, +2.0), (1.0e-5, +2.0)),
    ("dedekind-eta.png", _wrap(fp.eta), (-0.3, +0.3), (1.0e-5, +0.3)),
    # Dedekind eta = Ramanujan Delta ** 24; see
    # https://www.youtube.com/watch?v=s6sdEbGNdic
    # https://en.wikipedia.org/wiki/Ramanujan_tau_function
    #
    # TODO https://en.wikipedia.org/wiki/Euler_function
    # ("euler-function.png", _wrap(fp.eta), (-0.3, +0.3), (1.0e-5, +0.3)),
    #
    ("hankel1a.png", lambda z: hankel1(1.0, z), (-2, +2), (-2, +2)),
    ("hankel1b.png", lambda z: hankel1(3.1, z), (-3, +3), (-3, +3)),
    ("hankel2.png", lambda z: hankel2(1.0, z), (-2, +2), (-2, +2)),
    # lambert series
    ("lambert-1.png", lambert_1, (-1.1, 1.1), (-1.1, 1.1)),
    ("lambert-von-mangoldt.png", lambert_von_mangoldt, (-1.1, 1.1), (-1.1, 1.1)),
    ("lambert-liouville.png", lambert_liouville, (-1.1, 1.1), (-1.1, 1.1)),
    #
    # # https://www.dynamicmath.xyz
    # (
    #     "some-polynomial.png",
    #     lambda z: 0.926 * (z + 7.3857e-2 * z ** 5 + 4.5458e-3 * z ** 9),
    #     (-3, 3),
    #     (-3, 3),
    # ),
    # # non-analytic
    # (
    #     "non-analytic.png",
    #     lambda z: np.imag(np.exp(-1j * np.pi / 4) * z ** n)
    #     + 1j * np.imag(np.exp(1j * np.pi / 4) * (z - 1) ** 4),
    #     (-2.0, +3.0),
    #     (-2.0, +3.0),
    # ),
    # logistic regression:
    ("sigmoid.png", lambda z: 1.0 / (1.0 + np.exp(-z)), (-10, +10), (-10, +10)),
    ("euler-function.png", euler_function, (-1.1, 1.1), (-1.1, 1.1)),
    #
    # branch cuts
    ("sqrt-z2-1.png", lambda z: np.sqrt(z**2 - 1), (-2, +2), (-2, +2)),
    (
        "sqrt-z-1-sqrt-z+1.png",
        lambda z: np.sqrt(z - 1) * np.sqrt(z + 1),
        (-2, +2),
        (-2, +2),
    ),
    ("joukowski.png", lambda z: z + 1 / z, (-2.5, +2.5), (-2.5, +2.5)),
    ("loglog.png", lambda z: np.log(np.log(z)), (-3, +3), (-3, +3)),
    ("i-pow-z.png", lambda z: 1j**z, (-3, +3), (-3, +3)),
    ("z-pow-i.png", lambda z: z**1j, (-2, +2), (-2, +2)),
    # approximating exp
    ("exp-taylor-szego.png", exp_taylor_szego, (-1.5, +1.5), (-1.5, +1.5)),
    ("pade-exp.png", pade_exp, (-12, +12), (-12, +12)),
    # polynomials
    (
        "chebyshev-t10.png",
        lambda z: np.polynomial.chebyshev.chebval(z, [0] * 10 + [1]),
        (-1.5, +1.5),
        (-1.5, +1.5),
    ),
    (
        "legendre-p10.png",
        lambda z: np.polynomial.legendre.legval(z, [0] * 10 + [1]),
        (-1.5, +1.5),
        (-1.5, +1.5),
    ),
    ("kac-polynomial.png", kac_polynomial, (-1.5, +1.5), (-1.5, +1.5)),
    # rational
    ("blaschke.png", blaschke, (-1.5, +1.5), (-1.5, +1.5)),
    # natural boundaries
    ("lacunary-2k.png", inside_unit_disk(lacunary_2k), (-1.1, 1.1), (-1.1, 1.1)),
    ("lacunary-kfact.png", inside_unit_disk(lacunary_kfact), (-1.1, 1.1), (-1.1, 1.1)),
    # modular forms as functions of the nome q
    (
        "eisenstein-e4.png",
        inside_unit_disk(eisenstein(4, 240)),
        (-1.1, 1.1),
        (-1.1, 1.1),
    ),
    (
        "eisenstein-e6.png",
        inside_unit_disk(eisenstein(6, -504)),
        (-1.1, 1.1),
        (-1.1, 1.1),
    ),
    (
        "modular-discriminant.png",
        inside_unit_disk(modular_discriminant),
        (-1.1, 1.1),
        (-1.1, 1.1),
    ),
    ("modular-lambda.png", modular_lambda, (-2.0, +2.0), (1.0e-5, +2.0)),
    # Petersson-weighted modular forms: F(tau) * Im(tau)^(k/2)
    (
        "petersson-g4.png",
        petersson_weighted(eisenstein_g_q(2), 4),
        (-1.5, +1.5),
        (1.0e-5, +1.5),
    ),
    (
        "petersson-g6.png",
        petersson_weighted(eisenstein_g_q(3), 6),
        (-1.5, +1.5),
        (1.0e-5, +1.5),
    ),
    (
        "petersson-discriminant.png",
        inside_unit_disk(on_nome_disk(petersson_weighted(discriminant_q, 12))),
        (-1.1, 1.1),
        (-1.1, 1.1),
    ),
    # dynamics
    ("newton-z3-1.png", newton_z3m1, (-2, +2), (-2, +2)),
    ("julia.png", julia, (-1.6, +1.6), (-1.6, +1.6)),
    ("mandelbrot.png", mandelbrot, (-2.2, +0.8), (-1.5, +1.5)),
    # integrals
    ("dawson.png", dawsn, (-4, +4), (-4, +4)),
    ("shi.png", lambda z: shichi(z)[0], (-15, +15), (-15, +15)),
    ("li.png", _wrap(fp.li), (-5, +5), (-5, +5)),
    # polylogarithms
    ("polylog1.png", lambda z: -np.log(1 - z), (-3, +3), (-3, +3)),
    ("polylog2.png", _wrap(lambda z: fp.polylog(2, z)), (-3, +3), (-3, +3)),
    ("polylog3.png", _wrap(lambda z: fp.polylog(3, z)), (-3, +3), (-3, +3)),
    # zeta relatives
    ("dirichlet-beta.png", dirichlet_beta, (-30, +30), (-30, +30)),
    ("dirichlet-l3.png", dirichlet_l3, (-30, +30), (-30, +30)),
    ("zeta-critical-line.png", lambda z: zeta(0.5 + 1j * z), (-20, +20), (-20, +20)),
    # gamma relatives
    ("barnes-g.png", _wrap(fp.barnesg), (-5, +5), (-5, +5)),
    ("beta-z-half.png", _wrap(lambda z: fp.beta(z, 0.5)), (-5, +5), (-5, +5)),
    ("gammainc-1-3.png", _wrap(lambda z: fp.gammainc(1 / 3, z)), (-5, +5), (-5, +5)),
    # elliptic functions
    ("weierstrass-p-05.png", lambda z: weierstrass_p(z, 0.5), (-4, +4), (-4, +4)),
    (
        "weierstrass-p-prime-05.png",
        lambda z: weierstrass_p_prime(z, 0.5),
        (-4, +4),
        (-4, +4),
    ),
    ("weierstrass-p-09.png", lambda z: weierstrass_p(z, 0.9), (-4, +4), (-4, +4)),
    # modified Bessel functions
    ("bessel-i1.png", lambda z: iv(1, z), (-9, +9), (-9, +9)),
    ("bessel-i2.png", lambda z: iv(2, z), (-9, +9), (-9, +9)),
    ("bessel-i3.png", lambda z: iv(3, z), (-9, +9), (-9, +9)),
    ("bessel-k1.png", lambda z: kv(1, z), (-9, +9), (-9, +9)),
    ("bessel-k2.png", lambda z: kv(2, z), (-9, +9), (-9, +9)),
    ("bessel-k3.png", lambda z: kv(3, z), (-9, +9), (-9, +9)),
    # hypergeometric functions
    ("hyp0f1.png", lambda z: hyp0f1(1 / 2, z), (-6, +6), (-6, +6)),
    ("hyp1f1.png", lambda z: hyp1f1(1 / 3, 1 / 2, z), (-6, +6), (-6, +6)),
    ("hyp2f1.png", lambda z: hyp2f1(3, 4, 3 / 2, z), (-2, +2), (-2, +2)),
    # Mittag-Leffler
    ("mittag-leffler-05.png", lambda z: wofz(-1j * z), (-4, +4), (-4, +4)),
    ("mittag-leffler-075.png", lambda z: mittag_leffler(z, 0.75), (-6, +6), (-6, +6)),
    ("mittag-leffler-15.png", lambda z: mittag_leffler(z, 1.5), (-12, +12), (-12, +12)),
    #
    # from the calendars _Complex Beauties_
    ("cb-log-exp.png", lambda z: np.log(np.exp(z)), (-5, +5), (-5, +5)),
    (
        "cb-log-cos.png",
        lambda z: np.log(np.cos(z**5 - z**-5)),
        (-1.5, +1.5),
        (-1.5, +1.5),
    ),
    ("cb-adams-moulton.png", adams_moulton_error, (-1, +3), (-2, +2)),
    #
    (
        "cb-escher.png",
        lambda z: z ** (1 - 1j * np.log(256) / (2 * np.pi)),
        (-2, +2),
        (-2, +2),
    ),
    (
        "cb-exp-sin.png",
        lambda z: np.exp(np.sin(z) + 1j * z),
        (-2 * np.pi, 2 * np.pi),
        (-np.pi, np.pi),
    ),
    ("cb-germain.png", lambda z: z**4 + 4**z, (-9, +17), (-13, +13)),
    #
    ("cb-frostman.png", frostman, (-0.4, +0.4), (0.6, 1.4)),
    (
        "cb-nevanlinna.png",
        lambda z: np.exp(1j * np.pi / 3) + np.exp(1j * np.tan(z)),
        (1.25, 1.85),
        (-0.3, +0.3),
    ),
    (
        "cb-phragmen-lindeloef.png",
        lambda z: np.exp(np.exp(-1j * z)),
        (-3 * np.pi / 4, 3 * np.pi / 4),
        (2 - 3 * np.pi / 4, 2 + 3 * np.pi / 4),
    ),
    #
    ("cb-crc16.png", lambda z: 1 + z**5 + z**12 + z**16, (-1.4, +1.4), (-1.4, +1.4)),
    ("cb-wilkinson.png", wilkinson, (5, 23), (-9, +9)),
    (
        "cb-fejer.png",
        lambda z: (np.sin(5 * z / 2) / np.sin(z / 2)) ** 2 / 5,
        (-7, +7),
        (-7, +7),
    ),
    #
    (
        "cb-hermite.png",
        # normalized by sqrt(10!)
        lambda z: (
            np.exp(-(z**2) / 2)
            * np.polynomial.hermite_e.hermeval(z, [0] * 10 + [1])
            / np.sqrt(math.factorial(10))
        ),
        (-6, +6),
        (-3, +3),
    ),
    (
        "cb-laguerre.png",
        lambda z: np.exp(-z / 2) * eval_laguerre(8, z),
        (-10, +40),
        (-25, +25),
    ),
    ("cb-chebyshev-interpolation.png", chebyshev_interpolation_error, (-3, 3), (-3, 3)),
    #
    ("cb-runge.png", runge_rational, (-1.5, +1.5), (-1.5, +1.5)),
    ("cb-butterworth.png", butterworth, (-7, +7), (-7, +7)),
    ("cb-tanh-8-arctanh.png", lambda z: np.tanh(8 * np.arctanh(z)), (-2, 2), (-2, 2)),
    #
    ("cb-bernoulli-egf.png", lambda z: z / np.expm1(z), (-15, +15), (-15, +15)),
    (
        "cb-bernoulli-trigamma.png",
        _wrap(lambda z: fp.psi(1, 1 / z) / z),
        (-2.0, +0.5),
        (-1.25, +1.25),
    ),
    ("cb-liouville.png", lambda z: zeta(2 * z) / zeta(z), (-6, +6), (-1, +16)),
    #
    ("cb-rogers-ramanujan.png", rogers_ramanujan, (-1.5, +1.5), (-1.5, +1.5)),
    ("cb-tanh-cf.png", tanh_continued_fraction, (-8, +8), (-1, +15)),
    ("cb-kapteyn.png", kapteyn, (-1.5, +1.5), (-1.5, +1.5)),
    #
    ("cb-struve.png", _wrap(lambda z: fp.struveh(1, z)), (-15, +15), (-15, +15)),
    ("cb-tricomi.png", _wrap(lambda z: fp.hyperu(2, 11, z)), (-5, +5), (-5, +5)),
    (
        "cb-meijer-g.png",
        _wrap(lambda z: fp.meijerg([[5j], [0.5]], [[-5j], [-0.5]], z)),
        (-2, +2),
        (-2, +2),
    ),
    #
    ("cb-airy-bi-log-deriv.png", lambda z: airy(z)[3] / airy(z)[2], (-8, 8), (-8, 8)),
    (
        "cb-barnes-g-product.png",
        _wrap(lambda z: fp.barnesg(1 + z) * fp.barnesg(1 - z)),
        (-4, +4),
        (-4, +4),
    ),
    ("cb-riesz.png", riesz, (-120, +280), (-200, +200)),
    #
    ("cb-siegel.png", siegel, (-1.2, +1.9), (-1.2, +1.9)),
    (
        "cb-sierpinski.png",
        iterate(lambda z: z**2 - 1 / (16 * z**2), 5),
        (-1.5, +1.5),
        (-1.5, +1.5),
    ),
    (
        "cb-cantor-bouquet.png",
        iterate(lambda z: (1 / np.e + 1 / 50) * np.exp(z), 22),
        (-2, +8),
        (-5, +5),
    ),
    #
    (
        "cb-sin-iteration.png",
        iterate(lambda z: (1 + 0.2j) * np.sin(z), 20),
        (-5, +5),
        (-5, +5),
    ),
    ("cb-collatz.png", iterate(collatz, 4), (-0.5, +4.5), (-1, +1)),
    ("cb-newton-z5-1.png", newton_z5m1_error, (-2, +2), (-2, +2)),
]


def render(filename, fun, x, y):
    fig = plt.figure()
    cplot.plot(fun, x, y, add_colorbars=False, add_axes_labels=False)
    # f is evaluated at draw time; fig.savefig (unlike plt.savefig) draws only once
    with np.errstate(all="ignore"):
        fig.savefig(plot_dir / filename, transparent=True, bbox_inches="tight")
    plt.close(fig)


def _render_job(k):
    t = time.perf_counter()
    render(*args[k])
    return args[k][0], time.perf_counter() - t


jobs = [k for k, (filename, *_) in enumerate(args) if not only or filename in only]
# The figures are independent, so render them in parallel. The "fork" context lets the
# worker processes inherit `args` (lambdas can't be pickled).
with multiprocessing.get_context("fork").Pool() as pool:
    for filename, dt in pool.imap_unordered(_render_job, jobs):
        print(f"{dt:6.1f} s  {filename}", flush=True)

if not only:
    # Riemann sphere (needs pyvista and an off-screen capable VTK; on headless CI, e.g.,
    # pyvista/setup-headless-display-action)
    p = cplot.riemann_sphere(np.log, off_screen=True)
    p.screenshot(plot_dir / "riemann-log.png", window_size=(1024, 768))
