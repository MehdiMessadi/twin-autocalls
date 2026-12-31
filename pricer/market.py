"""From raw option quotes on SPY, QQQ or IWM to clean implied volatilities.

These options are American: they can be exercised early. Each price is read with a binomial tree that allows it, so the vol found is the one a
European option would have. The rate comes from Treasury yields, the dividend yield is the one that makes calls and puts agree.
"""
import numba as nb
import numpy as np
import pandas as pd

LADDER = np.array([1, 2, 3, 6, 9, 12, 18, 24, 30]) / 12      # target expiries, years
STEPS = 160
COLUMNS = ["t", "f", "q", "r", "k", "bid", "vol", "ask"]


@nb.njit(cache=True)
def american(s, k, t, r, q, vol, call, steps=STEPS, european=False):
    """Binomial price (Cox-Ross-Rubinstein), averaged over two consecutive tree sizes to remove the sawtooth error."""
    out = 0.0
    for n in (steps, steps + 1):
        dt = t / n
        u = np.exp(vol * np.sqrt(dt))
        p = (np.exp((r - q) * dt) - 1 / u) / (u - 1 / u)
        if p <= 0 or p >= 1:
            return np.nan
        d = np.exp(-r * dt)
        x = s * u ** (np.arange(2 * n + 1) - float(n))         # every price level the tree can visit
        e = np.maximum(x - k, 0) if call else np.maximum(k - x, 0)
        v = e[0::2].copy()
        a, b = d * p, d * (1 - p)
        for i in range(n - 1, -1, -1):
            for j in range(i + 1):
                v[j] = a * v[j + 1] + b * v[j]
                if not european:
                    v[j] = max(v[j], e[2 * j - i + n])
        out += v[0] / 2
    return out


@nb.njit(cache=True)
def implied_vol(price, s, k, t, r, q, call):
    lo, hi = 0.03, 2.5
    a, b = american(s, k, t, r, q, lo, call) - price, american(s, k, t, r, q, hi, call) - price
    while np.isnan(a) and lo < 0.3:
        lo *= 1.3
        a = american(s, k, t, r, q, lo, call) - price
    if not (a < 0 < b):
        return np.nan
    side = 0
    for _ in range(60):                                        # false position, Illinois variant
        m = (lo * b - hi * a) / (b - a)
        c = american(s, k, t, r, q, m, call) - price
        if abs(c) < 1e-6 * s or hi - lo < 1e-6:
            return m
        if c < 0:
            lo, a = m, c
            if side == -1:
                b /= 2
            side = -1
        else:
            hi, b = m, c
            if side == 1:
                a /= 2
            side = 1
    return m


class Rates:
    """Treasury yields, turned into continuous rates and interpolated by maturity."""

    MAT = {"DGS3MO": 0.25, "DGS1": 1.0, "DGS2": 2.0, "DGS3": 3.0, "DGS5": 5.0}

    def __init__(self, path):
        d = pd.read_csv(path, index_col=0, parse_dates=True)[list(self.MAT)]
        self.d = 2 * np.log1p(d.ffill() / 200)

    def curve(self, day):
        y = self.d.loc[:day].iloc[-1].to_numpy()
        return lambda t: np.interp(t, list(self.MAT.values()), y)


def load(path, days):
    """Quotes of several days, with a real bid and ask. {day: table}"""
    days = pd.DatetimeIndex(days)
    d = pd.read_parquet(path, columns=["date", "expiration", "strike", "type", "bid", "ask"])
    d["date"] = pd.to_datetime(d.date)
    d = d[d.date.isin(days)]
    d = d[(d.bid > 0) & (d.ask > d.bid)].copy()
    d["strike"], d["call"] = d.strike.astype(float), d.type.str.lower().str[0] == "c"
    d["t"] = (pd.to_datetime(d.expiration) - d.date).dt.days / 365
    d["mid"] = (d.bid.astype(float) + d.ask.astype(float)) / 2
    return dict(list(d.groupby("date")))


def fund_price(d, close, rate, next_dividend):
    """Price of the fund at the hour of the quotes. They are taken after its close, and it can move in between.

    Read by put-call parity on the first expiry before the next dividend, where early exercise has almost no value: median of the four strikes
    closest to the close. Without such an expiry the close is kept.
    """
    d = d[(d.t > 0) & (d.t < 0.36) & (pd.to_datetime(d.expiration) < next_dividend) & ((d.strike / close - 1).abs() < 0.06)]
    for t, g in d.groupby("t"):
        c, p = (g[g.call == f].drop_duplicates("strike").set_index("strike").mid for f in (True, False))
        x = (c - p).dropna()
        x = x.iloc[np.argsort(np.abs(x.index.to_numpy() - close), kind="stable")[:4]]
        if len(x) == 4:
            return float(np.median(np.exp(-float(rate(max(t, 0.25))) * t) * x.index + x))
    return float(close)


def dividend_yield(c, p, spot, t, r, near):
    """The yield for which calls and puts close to the money have the same implied vol."""
    def gap(q):
        z = [implied_vol(c.mid[k], spot, k, t, r, q, True) - implied_vol(p.mid[k], spot, k, t, r, q, False) for k in near]
        return np.nanmedian(z) if np.isfinite(z).sum() >= 3 else np.nan

    grid = np.linspace(-0.04, 0.08, 7)
    g = np.array([gap(q) for q in grid])
    for i in range(len(grid) - 1):
        if np.isfinite(g[i]) and np.isfinite(g[i + 1]) and g[i] * g[i + 1] <= 0:
            lo, hi, a = grid[i], grid[i + 1], g[i]
            for _ in range(14):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if gap(m) * a > 0 else (lo, m)
            return 0.5 * (lo + hi)
    return np.nan


def quotes(d, spot, rate, width=2.6, per_expiry=22):
    """Implied vols by expiry: t, forward, log-moneyness k, vol at the bid, the mid and the ask. Only out-of-the-money options, the most liquid."""
    out, ts = [], np.sort(d.t.unique())
    ts = ts[ts > 15 / 365]
    keep = sorted({ts[np.abs(ts - x).argmin()] for x in LADDER if x < ts.max() + 0.15} | {ts.max()})
    for t in keep:
        g, r = d[d.t == t], float(rate(t))
        c, p = (g[g.call == f].drop_duplicates("strike").set_index("strike") for f in (True, False))
        near = sorted(c.index.intersection(p.index), key=lambda x: abs(x - spot))[:6]
        if len(near) < 4:
            continue
        q = dividend_yield(c, p, spot, t, r, near)
        if not np.isfinite(q):
            continue
        f = spot * np.exp((r - q) * t)
        atm = implied_vol(p.mid[near[0]], spot, near[0], t, r, q, False)
        ks = np.concatenate([p.index[p.index <= f], c.index[c.index > f]])
        z = np.log(ks / f)
        ok = (z > -width * atm * np.sqrt(t) * 1.25) & (z < width * atm * np.sqrt(t) * 0.8)
        ks, z = ks[ok], z[ok]
        if len(ks) < 6:
            continue
        for i in sorted({int(np.abs(z - x).argmin()) for x in np.linspace(z.min(), z.max(), per_expiry)}):
            call = ks[i] > f
            o = (c if call else p).loc[ks[i]]
            v = [implied_vol(float(x), spot, ks[i], t, r, q, call) for x in (o.bid, o.mid, o.ask)]
            if np.all(np.isfinite(v)) and v[2] - v[0] < 0.35 * v[1]:
                out.append((t, f, q, r, z[i], *v))
    q = pd.DataFrame(out, columns=COLUMNS)
    return q[q.groupby("t").k.transform("size") >= 6]
