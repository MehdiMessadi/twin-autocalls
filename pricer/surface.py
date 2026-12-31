"""Volatility surface without arbitrage, and the local volatility that comes from it."""
import numpy as np
from scipy.optimize import least_squares

GRID = np.linspace(-1.2, 0.8, 161)


def svi(p, k):
    a, b, rho, m, s = p
    x = k - m
    r = np.sqrt(x * x + s * s)
    return a + b * (rho * x + r), b * (rho + x / r), b * s * s / r**3


def density(p, k):
    """Proportional to the probability density. Negative means a butterfly arbitrage."""
    w, d, dd = svi(p, k)
    return (1 - k * d / (2 * w)) ** 2 - d * d / 4 * (1 / w + 0.25) + dd / 2


class Surface:
    """One SVI smile per expiry. Total variance is linear in time between two expiries, at constant log-moneyness."""

    def __init__(self, t, params, q, rate):
        """rate(t): continuous Treasury rate. q: dividend yield for each expiry."""
        self.t, self.p, self.q, self.rate = np.asarray(t), np.asarray(params), np.asarray(q), rate

    def smile(self, i, k):
        return svi(self.p[i], k)

    def total(self, k, t):
        """Total variance, its derivatives in k, and in time."""
        k = np.asarray(k, float)
        i = int(np.searchsorted(self.t, t, side="right"))
        if i == 0:
            w = self.smile(0, k)
            return tuple(x * t / self.t[0] for x in w) + (w[0] / self.t[0],)
        i = min(i, len(self.t) - 1)
        a, b = self.smile(i - 1, k), self.smile(i, k)
        h = (t - self.t[i - 1]) / (self.t[i] - self.t[i - 1])
        return tuple(x + h * (y - x) for x, y in zip(a, b)) + ((b[0] - a[0]) / (self.t[i] - self.t[i - 1]),)

    def vol(self, k, t):
        return np.sqrt(self.total(k, t)[0] / t)

    def local_var(self, k, t):
        """Dupire formula."""
        w, d, dd, wt = self.total(np.clip(k, -1.3, 0.9), max(t, 1e-4))
        kk = np.clip(k, -1.3, 0.9)
        g = (1 - kk * d / (2 * w)) ** 2 - d * d / 4 * (1 / w + 0.25) + dd / 2
        return np.clip(np.maximum(wt, 1e-5) / np.maximum(g, 0.02), 0.0009, 4.0)

    def forward(self, t):
        """Forward as a multiple of the spot."""
        t = np.asarray(t, float)
        return np.exp(self.rate(t) * t - np.interp(t, np.r_[0, self.t], np.r_[0, self.q * self.t]) - self.q[-1] * np.maximum(t - self.t[-1], 0))

    def discount(self, t, spread=0.0):
        t = np.asarray(t, float)
        return np.exp(-(self.rate(t) + spread) * t)

    def shifted(self, dv):
        """Every implied vol moved by dv, for the vega."""
        out = Surface(self.t, self.p.copy(), self.q, self.rate)
        old = self.total
        def total(k, t):
            w, d, dd, wt = old(k, t)
            s = np.sqrt(w / t)
            m, sk, st = s + dv, d / (2 * s * t), (wt - w / t) / (2 * s * t)
            skk = (dd / t - 2 * sk**2) / (2 * s)
            return m * m * t, 2 * m * sk * t, 2 * t * (sk**2 + m * skk), m * m + 2 * m * st * t
        out.total = total
        return out


def fit(q, rate):
    """Fit all expiries in order. Penalties keep each density positive and total variance increasing in time."""
    ts, params, last, divs = [], [], None, []
    for t, g in q.groupby("t"):
        k, v = g.k.to_numpy(), g.vol.to_numpy()
        weight = 1 / np.maximum(g.ask.to_numpy() - g.bid.to_numpy(), 0.004)
        weight /= weight.mean()
        w0 = np.interp(0, k, v) ** 2 * t
        lo, hi = min(k.min() * 1.6, -0.25), max(k.max() * 1.6, 0.2)
        z = GRID[(GRID >= lo) & (GRID <= hi)]

        if last is not None:                                  # total variance is compared where the previous expiry had quotes, not in its far wings
            zc = np.linspace(1.15 * span[0], 1.15 * span[1], 60)

        def loss(p):
            w = svi(p, k)[0]
            e = 100 * weight * (np.sqrt(np.maximum(w, 1e-8) / t) - v)
            wz = svi(p, z)[0]
            pen = [40 * np.minimum(density(p, z) - 0.03, 0), 400 * np.minimum(wz - 1e-5, 0)]
            if last is not None:
                pen.append(400 / np.sqrt(w0) * np.minimum(svi(p, zc)[0] - last(zc) - 1e-4 * (t - ts[-1]), 0))
            return np.concatenate([e, *pen])

        best = None
        for rho in (-0.8, -0.4):
            for s in (0.08, 0.25):
                x0 = [w0 * 0.5, w0 / (2 * s) if s > 0.1 else 0.4 * np.sqrt(w0), rho, 0.0, s]
                r = least_squares(loss, np.clip(x0, [-0.9, 1e-4, -0.98, -0.9, 0.006], [1.9, 1.9, 0.5, 0.9, 1.9]),
                                  bounds=([-1, 1e-5, -0.995, -1, 0.005], [2, 2, 0.6, 1, 2]), max_nfev=400)
                if best is None or r.cost < best.cost:
                    best = r
        p = best.x
        params.append(p)
        ts.append(t)
        last = lambda x, p=p: svi(p, x)[0]
        span = (k.min(), k.max())
        divs.append(g.q.iloc[0])
    s = Surface(ts, params, divs, rate)
    err = np.concatenate([s.vol(g.k.to_numpy(), t) - g.vol.to_numpy() for t, g in q.groupby("t")])
    return s, 100 * float(np.sqrt(np.mean(err**2)))
