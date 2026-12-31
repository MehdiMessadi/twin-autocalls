"""Step 3. Price every note under the three models. Output: results/prices.csv and results/twin_models.csv. About an hour on two cores."""
import numpy as np
import pandas as pd

from common import FUND, OUT, dates_of, funds, notes, surfaces
from pricer import models, product

PATHS, SPREADS = 100_000, (0.0, 0.01, 0.02, 0.03)
MOVES = (-1.0, -0.5, 0.5, 0.99)          # correlation moved by this share of its distance to 1


def terms(x, coupon):
    d = dates_of(x)
    return product.Autocall(d, product.call_dates(len(d), x.per_year, x.first_call, x.call_every), coupon / 100, x.per_year, x.coupon_barrier / 100, x.call / 100, x.protection / 100)


def correlation(close, day, names):
    """Daily returns over the year before the trade date."""
    r = np.log(close[names]).diff().loc[:day].iloc[-252:]
    return r.corr().to_numpy()


class Day:
    """Everything that depends on the fund and the date only: tables of local variance, the Heston model and its correction."""

    def __init__(self, surf, years):
        self.s, self.n = surf, models.steps([years])[1] + 3
        self.local = models.local_table(surf, self.n)
        self.heston, self.rmse = models.fit_heston(surf)
        self.lev = models.leverage(self.local, self.heston)


def run(note, days, corr, model, paths=PATHS, seed=1):
    s = [d.s for d in days]
    t = {"flat": lambda d: models.flat_table(d.s, note.dates[-1]), "local": lambda d: d.local, "lsv": lambda d: d.lev}[model]
    p = models.simulate(s, [t(d) for d in days], note.dates, corr, [d.heston for d in days] if model == "lsv" else None, paths, seed)
    return p.min(axis=2)


def main():
    surf, close, cache = surfaces(), funds(), {}

    def get(day, names, years):
        out = []
        for u in names.split("+"):
            k = (f"{day:%Y-%m-%d}", FUND[u])
            if k not in cache:
                cache[k] = Day(surf[k], years)
            out.append(cache[k])
        return out

    t = pd.read_csv(OUT / "twins.csv", parse_dates=["trade", "maturity"])
    rows = []
    for _, x in t[t.years < 3.1].iterrows():
        days, note = get(x.trade, x["names"], 3.02), terms(x, x.coupon_a)
        corr = correlation(close, x.trade, [FUND[u] for u in x["names"].split("+")])
        df = days[0].s.discount(np.array(note.dates))
        row = {"pair": x.pair, "last_listed": min(d.s.t[-1] for d in days)}
        for m in ("flat", "local", "lsv"):
            v = product.value(note, run(note, days, corr, m), df)
            row |= {f"unit_{m}": v.unit, f"base_{m}": v.base, f"life_{m}": v.stats["life"]}
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "twin_models.csv", index=False)
        print(x.pair, flush=True)
    cache.clear()

    rows = []
    for _, x in notes().iterrows():
        days, note = get(x.trade, x["names"], 2.05), terms(x, x.coupon)
        names = [FUND[u] for u in x["names"].split("+")]
        corr = correlation(close, x.trade, names)
        jobs = [("flat", 0.0, PATHS), ("local", 0.0, PATHS), ("lsv", 0.0, PATHS)] + [("local", m, PATHS // 2) for m in MOVES if len(names) > 1]
        for model, move, paths in jobs:
            c = corr + move * (1 - corr)
            if np.linalg.eigvalsh(c)[0] < 1e-4:               # not a possible correlation matrix
                continue
            p = run(note, days, c, model, paths)
            for sp in SPREADS if model == "local" else SPREADS[:1]:
                v = product.value(note, p, days[0].s.discount(np.array(note.dates), sp))
                rows.append(dict(note=x.note, model=model, move=move, spread=sp, corr=(c.sum() - len(c)) / max(len(c) * (len(c) - 1), 1) if len(c) > 1 else None,
                                 base=v.base, unit=v.unit, price=v.price, error=v.error, fair_coupon=v.fair_coupon(), **v.stats))
        pd.DataFrame(rows).to_csv(OUT / "prices.csv", index=False)
        print(x.note, flush=True)
        cache = {k: v for k, v in cache.items() if k[0] >= f"{x.trade:%Y-%m-%d}"}


if __name__ == "__main__":
    main()
