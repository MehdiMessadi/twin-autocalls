"""One real pair of notes, priced in a minute. Needs no download.

    python demo.py            # Citigroup, S&P 500, 6 May 2020
    python demo.py T12        # any single-index pair of results/twins.csv
"""
import sys

import numpy as np
import pandas as pd

from common import FUND, OUT, dates_of, surfaces
from pricer import models, product


def main(pair="T05"):
    x = pd.read_csv(OUT / "twins.csv", parse_dates=["trade"]).set_index("pair").loc[pair]
    if "+" in x["names"] or x.years > 3.1:
        raise SystemExit("choose a pair on one index, of 3 years or less")
    s, d = surfaces()[(f"{x.trade:%Y-%m-%d}", FUND[x["names"]])], dates_of(x)
    note = product.Autocall(d, product.call_dates(len(d), x.per_year, x.first_call, x.call_every), x.coupon_a / 100, x.per_year, x.coupon_barrier / 100, 1.0, x.protection / 100)
    df = s.discount(np.array(d))
    print(f"{x.bank}, {x['names']}, {x.trade:%d %B %Y}, {x.years:.0f} years, barriers at {x.protection:.0f}%")
    print(f"Coupon {x.coupon_a}% with a commission of {100 * x.commission_a:.2f}%, or {x.coupon_b}% without\n")

    n = models.steps(d)[1]
    local = models.local_table(s, n)
    h, _ = models.fit_heston(s)
    print(f"{'':28}{'price':>8}{'fair coupon':>13}{'years of coupon':>17}{'life':>7}{'loss':>7}")
    for name, table, heston in (("constant volatility", models.flat_table(s, d[-1]), None), ("local volatility", local, None), ("local-stochastic volatility", models.leverage(local, h), [h])):
        v = product.value(note, models.simulate([s], [table], d, heston=heston), df)
        print(f"{name:28}{100 * v.price:8.2f}{100 * v.fair_coupon():12.2f}%{v.unit:17.3f}{v.stats['life']:7.2f}{100 * v.stats['loss']:6.1f}%")
    print(f"{'the bank':28}{100 * x.estimated_a:8.2f}{'':13}{100 * (x.estimated_b - x.estimated_a) / (x.coupon_b - x.coupon_a):17.3f}\n")

    p = lambda spot=1.0, surf=s: models.pde(note, surf, spot=spot)
    print("Greeks under local volatility, by finite differences, for 100 invested")
    print(f"  price by finite differences     {100 * p():7.2f}")
    print(f"  index up 1%                     {100 * (p(1.005) - p(0.995)):+7.2f}")
    print(f"  all volatilities up 1 point     {100 * (p(surf=s.shifted(0.005)) - p(surf=s.shifted(-0.005))):+7.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
