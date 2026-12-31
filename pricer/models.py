"""Three models that see the same market: constant vol, local vol, local-stochastic vol. For one index or for the worst of several.

Monte Carlo for all of them. A finite difference solver checks the first two on one index.
"""
from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy.optimize import least_squares

YEAR, NX, X0, X1 = 252, 801, -2.5, 1.5
XG = np.linspace(X0, X1, NX)


def steps(dates):
    n = np.rint(np.asarray(dates) * YEAR).astype(np.int64)
    return n, int(n[-1])


def local_table(surface, n):
    """Local variance at the middle of each day, on the grid of ln(S / forward)."""
    return np.array([surface.local_var(XG, (i + 0.5) / YEAR) for i in range(n)])


@nb.njit(parallel=True, cache=True)
def walk(tables, obs, half, seed, chol, heston):
    """Paths of S / forward on the observation days, in antithetic pairs: paths x dates x indices.

    tables: index x day x level, a variance. heston: one row (v0, kappa, theta, xi, rho) per index, or no row at all. With Heston, the variance is
    table * v. The indices are correlated through their prices; the part of each vol that is not driven by its own index is independent.
    """
    m, n = tables.shape[0], tables.shape[1]
    dt, h, sv, block = 1.0 / YEAR, XG[1] - XG[0], len(heston) > 0, 500
    sq, out = np.sqrt(dt), np.empty((2 * half, len(obs), m))
    for b in nb.prange((half + block - 1) // block):
        np.random.seed(seed * 100003 + b)
        z, e = np.empty((n, m)), np.zeros((n, m))
        for p in range(b * block, min(half, (b + 1) * block)):
            for i in range(n):
                g = np.empty(m)
                for a in range(m):
                    g[a] = np.random.standard_normal()
                for a in range(m):
                    z[i, a] = 0.0
                    for c in range(a + 1):
                        z[i, a] += chol[a, c] * g[c]
                if sv:
                    for a in range(m):
                        e[i, a] = np.random.standard_normal()
            for side in range(2):
                sg = 1.0 - 2 * side
                for a in range(m):
                    x, o = 0.0, 0
                    v = heston[a, 0] if sv else 1.0
                    for i in range(n):
                        y = min(max((x - X0) / h, 0.0), NX - 1.0001)
                        j = int(y)
                        s2 = tables[a, i, j] + (y - j) * (tables[a, i, j + 1] - tables[a, i, j])
                        if sv:
                            vp, rho = max(v, 0.0), heston[a, 4]
                            s2 *= vp
                            v += heston[a, 1] * (heston[a, 2] - vp) * dt + heston[a, 3] * np.sqrt(vp) * sq * sg * (rho * z[i, a] + np.sqrt(1 - rho * rho) * e[i, a])
                        x += -0.5 * s2 * dt + np.sqrt(s2) * sq * sg * z[i, a]
                        if i + 1 == obs[o]:
                            out[2 * p + side, o, a] = np.exp(x)
                            o += 1
    return out


def flat_table(surface, date):
    """Constant vol: the at-the-money vol of the last date."""
    return np.full((steps([date])[1], NX), surface.vol(np.zeros(1), date)[0] ** 2)


def simulate(surfaces, tables, dates, corr=None, heston=None, paths=100_000, seed=1):
    """Each index on each date, as a share of its level at the sale: paths x dates x indices."""
    obs, n = steps(dates)
    m = len(tables)
    chol = np.linalg.cholesky(np.eye(m) if corr is None else np.asarray(corr, float))
    h = np.array([[x.v0, x.kappa, x.theta, x.xi, x.rho] for x in heston]) if heston else np.zeros((0, 5))
    p = walk(np.stack([t[:n] for t in tables]), obs, paths // 2, seed, chol, h)
    p /= p.mean(axis=0)                                        # the average must be the forward: removes the sampling error on it
    return p * np.stack([s.forward(np.asarray(dates)) for s in surfaces], axis=-1)


# ---------------------------------------------------------------- stochastic vol
@dataclass(frozen=True)
class Heston:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def cf(self, u, t):
        """Characteristic function of ln(S / forward), in the form that stays continuous."""
        a = self.kappa - 1j * self.rho * self.xi * u
        d = np.sqrt(a * a + self.xi**2 * (1j * u + u * u))
        g = (a - d) / (a + d)
        e = np.exp(-d * t)
        c = self.kappa * self.theta / self.xi**2 * ((a - d) * t - 2 * np.log((1 - g * e) / (1 - g)))
        return np.exp(c + self.v0 * (a - d) / self.xi**2 * (1 - e) / (1 - g * e))

    def call(self, k, t):
        """Undiscounted call on forward 1, strike exp(k) (Lewis formula)."""
        x, w = np.polynomial.legendre.leggauss(96)
        top = min(250.0, 9 / np.sqrt(max(self.v0, self.theta) * t) + 40)
        u, w = (x + 1) * top / 2, w * top / 2
        f = self.cf(u - 0.5j, t) / (u * u + 0.25)
        return 1 - np.exp(k / 2) / np.pi * (np.real(np.exp(-1j * np.outer(k, u)) * f) @ w)


def bs_call(k, w):
    from scipy.special import ndtr
    s = np.sqrt(w)
    return ndtr(-k / s + s / 2) - np.exp(k) * ndtr(-k / s - s / 2)


def fit_heston(surface, t_min=0.2):
    """Closest Heston model to the surface, from 3 months on. It gives the dynamics; the local part then repairs the prices."""
    ts = [t for t in surface.t if t >= t_min]
    pts = []
    for t in ts:
        s = surface.vol(np.zeros(1), t)[0] * np.sqrt(t)
        k = s * np.linspace(-1.8, 1.2, 9)
        w = surface.total(k, t)[0]
        d = -k / np.sqrt(w) + np.sqrt(w) / 2
        vega = np.exp(-d * d / 2) / np.sqrt(2 * np.pi) * np.sqrt(t)
        pts.append((t, k, bs_call(k, w), np.maximum(vega, 0.02)))
    a0 = surface.vol(np.zeros(1), ts[0])[0] ** 2
    b0 = surface.vol(np.zeros(1), ts[-1])[0] ** 2
    f = lambda p: np.concatenate([100 * (Heston(*p).call(k, t) - c) / v for t, k, c, v in pts])
    r = least_squares(f, [a0, 2.0, b0, 0.6, -0.7], bounds=([1e-3, 0.3, 1e-3, 0.05, -0.95], [1.5, 8, 0.8, 2.5, -0.1]), max_nfev=80)
    return Heston(*r.x), float(np.sqrt(np.mean(r.fun**2)))


@nb.njit(parallel=True, cache=True)
def push(x, v, lev, z1, z2, kappa, theta, xi, rho):
    dt, h = 1.0 / YEAR, XG[1] - XG[0]
    sq, rb = np.sqrt(dt), np.sqrt(1 - rho * rho)
    for i in nb.prange(len(x)):
        y = min(max((x[i] - X0) / h, 0.0), NX - 1.0001)
        j = int(y)
        vp = max(v[i], 0.0)
        s2 = (lev[j] + (y - j) * (lev[j + 1] - lev[j])) * vp
        x[i] += -0.5 * s2 * dt + np.sqrt(s2) * sq * z1[i]
        v[i] += kappa * (theta - vp) * dt + xi * np.sqrt(vp) * sq * (rho * z1[i] + rb * z2[i])


def leverage(table, h, particles=60_000, seed=11, bins=100):
    """Particle method (Guyon and Henry-Labordere): the factor that makes the stochastic model reprice every vanilla option.

    factor(x, t) = local variance(x, t) / average of v among particles that are at x at time t.
    """
    rng, half = np.random.default_rng(seed), particles // 2
    x, v, out = np.zeros(2 * half), np.full(2 * half, h.v0), np.empty_like(table)
    for i in range(len(table)):
        if i == 0:
            cond = np.full(NX, h.v0)
        else:
            c = np.quantile(x, np.linspace(0.0005, 0.9995, bins + 1))
            idx = np.clip(np.searchsorted(c, x) - 1, 0, bins - 1)
            n = np.bincount(idx, minlength=bins)
            mid = np.bincount(idx, x, minlength=bins) / np.maximum(n, 1)
            cond = np.interp(XG, mid[n > 20], (np.bincount(idx, np.maximum(v, 0), minlength=bins) / np.maximum(n, 1))[n > 20])
        out[i] = table[i] / np.maximum(cond, 1e-5)
        a, b = rng.standard_normal(half), rng.standard_normal(half)
        push(x, v, out[i], np.r_[a, -a], np.r_[b, -b], h.kappa, h.theta, h.xi, h.rho)
    return out


# ---------------------------------------------------------------- PDE, second method
@nb.njit(cache=True)
def solve_step(v, var, h, dt, th):
    m, n = v.shape
    cp, dp = np.empty(n), np.empty(n)
    for r in range(m):
        for j in range(n):
            a = 0.5 * var[j]
            lo, up = (a / h**2 + a / (2 * h), a / h**2 - a / (2 * h)) if 0 < j < n - 1 else (0.0, 0.0)
            di = -2 * a / h**2 if 0 < j < n - 1 else 0.0
            rhs = v[r, j] + (1 - th) * dt * (di * v[r, j] + (lo * v[r, j - 1] + up * v[r, j + 1] if 0 < j < n - 1 else 0.0))
            b = 1 - th * dt * di
            if j == 0:
                cp[j], dp[j] = -th * dt * up / b, rhs / b
            else:
                m_ = b + th * dt * lo * cp[j - 1]
                cp[j], dp[j] = -th * dt * up / m_, (rhs + th * dt * lo * dp[j - 1]) / m_
        v[r, n - 1] = dp[n - 1]
        for j in range(n - 2, -1, -1):
            v[r, j] = dp[j] - cp[j] * v[r, j + 1]


def pde(note, surface, spread=0.0, nx=1201, flat=None, spot=1.0):
    """Price of a note on one index by finite differences. `flat`: constant vol. `spot`: index today, as a share of the level at the sale."""
    obs, n = steps(note.dates)
    top = 7 * (flat if flat else surface.vol(np.zeros(1), note.dates[-1])[0]) * np.sqrt(note.dates[-1])
    x = np.linspace(-top, top, nx)
    h = x[1] - x[0]
    df, fw = surface.discount(np.array(note.dates), spread), surface.forward(np.array(note.dates)) * spot
    above = lambda b, f: np.clip((x - np.log(b / f)) / h + 0.5, 0, 1)
    v = np.zeros((2, nx))                                             # redemption, coupons
    for i in range(len(obs) - 1, -1, -1):
        s = fw[i] * np.exp(x)
        if i == len(obs) - 1:
            a = above(note.protection, fw[i])
            v[0] = df[i] * (a + (1 - a) * s)
        elif note.calls[i]:
            a = above(note.call, fw[i])
            v[0] = df[i] * a + (1 - a) * v[0]
            v[1] = (1 - a) * v[1]
        v[1] += df[i] / note.per_year * above(note.coupon_barrier, fw[i])
        first = obs[i - 1] if i else 0
        for m, d in enumerate(range(obs[i] - 1, first - 1, -1)):
            var = np.full(nx, flat**2) if flat else surface.local_var(x, (d + 0.5) / YEAR)
            if m < 2:                                                 # small implicit steps after each date smooth the jumps
                for _ in range(4):
                    solve_step(v, var, h, 0.25 / YEAR, 1.0)
            else:
                solve_step(v, var, h, 1 / YEAR, 0.5)
    c = nx // 2
    return float(v[0, c] + note.coupon * v[1, c])
