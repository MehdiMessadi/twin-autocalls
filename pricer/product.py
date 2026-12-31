"""The note. All levels are shares of the index on the sale date, all amounts are for 1 invested."""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Autocall:
    """Phoenix autocall on one index, or on the worst of several.

    On each date: if the (worst) index is at or above `coupon_barrier`, the coupon is paid. On a call date, if it is at or above `call`, 1 is paid
    back and the note ends. At the last date: 1 if the index is at or above `protection`, otherwise the index itself.
    """

    dates: tuple                 # observation dates, in years
    calls: tuple                 # can the note be called on that date?
    coupon: float                # per year
    per_year: int                # number of coupons per year
    coupon_barrier: float = 0.70
    call: float = 1.0
    protection: float = 0.70

    def with_coupon(self, c):
        return replace(self, coupon=c)


def call_dates(n, per_year, first, every):
    """first, every: in months."""
    m = [(i + 1) * 12 // per_year for i in range(n)]
    return tuple(x >= first and (x - first) % every == 0 for x in m)


def phoenix(years=2.0, per_year=4, coupon=0.08, first=3, every=3, **kw):
    n = round(years * per_year)
    return Autocall(tuple((i + 1) / per_year for i in range(n)), call_dates(n, per_year, first, every), coupon, per_year, **kw)


def cashflows(note, s, df):
    """For each path: discounted redemption, and discounted years of coupon. s: paths x dates, the (worst) index."""
    n, last = len(s), len(note.dates) - 1
    alive, base, unit, life = np.ones(n, bool), np.zeros(n), np.zeros(n), np.zeros(n)
    called = np.zeros(n, bool)
    for i, t in enumerate(note.dates):
        x = s[:, i]
        unit += df[i] * (alive & (x >= note.coupon_barrier)) / note.per_year
        if i == last:
            base += df[i] * alive * np.where(x >= note.protection, 1.0, x)
            life += t * alive
            loss = alive & (x < note.protection)
        elif note.calls[i]:
            now = alive & (x >= note.call)
            base += df[i] * now
            life += t * now
            called |= now
            alive &= ~now
    return base, unit, dict(called=called.mean(), loss=loss.mean(), life=life.mean())


@dataclass(frozen=True)
class Value:
    """price = base + coupon x unit. `unit` is the number of years of coupon the client can expect, discounted."""

    base: float
    unit: float
    error: float                 # standard error of the price
    stats: dict
    coupon: float

    @property
    def price(self):
        return self.base + self.coupon * self.unit

    def fair_coupon(self, target=1.0):
        """Coupon that makes the note worth `target`."""
        return (target - self.base) / self.unit


def value(note, s, df):
    """s: paths x dates, or paths x dates x indices. With several indices only the worst one counts."""
    s = s.min(axis=2) if s.ndim == 3 else s
    b, u, st = cashflows(note, s, df)
    x = b + note.coupon * u
    x = 0.5 * (x[0::2] + x[1::2])                       # antithetic pairs
    return Value(float(b.mean()), float(u.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), {k: float(v) for k, v in st.items()}, note.coupon)
