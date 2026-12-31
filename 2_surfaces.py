"""Step 2. One volatility surface per fund and trade date. Output: results/surfaces.json

Option files (not included): https://github.com/anahatsingh-ui/options-dataset-hist, copied to data/options/<fund>/
Treasury yields: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO,DGS1,DGS2,DGS3,DGS5 saved as data/treasury.csv
"""
import json

import numpy as np
import pandas as pd

from common import DATA, FUND, OUT, dividend_days, funds, notes, rates
from pricer import market, surface


def wanted():
    t = pd.read_csv(OUT / "twins.csv", parse_dates=["trade"])
    x = pd.concat([notes()[["trade", "names"]], t[t.years < 3.1][["trade", "names"]]])
    return sorted({(d, FUND[u]) for d, names in zip(x.trade, x["names"]) for u in names.split("+")})


def main():
    p, r, ex, out = funds(), rates(), dividend_days(), []
    want = pd.DataFrame(wanted(), columns=["day", "fund"])
    for (fund, year), g in want.groupby(["fund", want.day.dt.year]):
        chains = market.load(DATA / "options" / fund / f"options_{year}.parquet", g.day)
        for day in g.day:
            rate = r.curve(day)
            if day not in chains:
                print(day.date(), fund, "no options")
                continue
            spot = market.fund_price(chains[day], p[fund][day], rate, ex[fund][ex[fund] > day][0])
            q = market.quotes(chains[day], spot, rate)
            s, rmse = surface.fit(q, rate)
            mat = np.array(list(r.MAT.values()))
            out.append(dict(day=f"{day:%Y-%m-%d}", fund=fund, moved=round(100 * (spot / p[fund][day] - 1), 3), t=s.t.round(5).tolist(), svi=[[round(float(v), 7) for v in x] for x in s.p], dividend=s.q.round(6).tolist(),
                            rate_t=mat.tolist(), rate=[round(float(rate(m)), 6) for m in mat], quotes=len(q), rmse=round(rmse, 3), half_spread=round(float(50 * (q.ask - q.bid).median()), 3)))
        print(fund, year, len(g), "dates", flush=True)
    (OUT / "surfaces.json").write_text(json.dumps(out))
    d = pd.DataFrame(out)
    d["last"] = d.t.str[-1]
    print(d[["moved", "quotes", "rmse", "half_spread", "last"]].describe().round(3).to_string())
    print(d.nlargest(6, "rmse")[["day", "fund", "quotes", "rmse", "half_spread", "last"]].to_string())
    print(d.nsmallest(6, "last")[["day", "fund", "quotes", "rmse", "half_spread", "last"]].to_string())


if __name__ == "__main__":
    main()
