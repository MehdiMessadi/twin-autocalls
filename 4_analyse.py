"""Step 4. The three tests and the other results. Output: results/summary.json and results/outcomes.csv"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from common import DATA, FUND, OUT, funds, notes, surfaces

RNG = np.random.default_rng(7)


def boot(f, groups, n=4000, rng=RNG):
    """95% interval of f(row numbers), drawing whole groups with replacement."""
    g = [np.flatnonzero(groups == k) for k in np.unique(groups)]
    x = [f(np.concatenate([g[i] for i in rng.integers(len(g), size=len(g))])) for _ in range(n)]
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]


def twins():
    t = pd.read_csv(OUT / "twins.csv", parse_dates=["trade"])
    t["extra_coupon"] = t.coupon_b - t.coupon_a
    t["commission"] = 100 * (t.commission_a - t.commission_b)
    t["unit_bank"] = 100 * (t.estimated_b - t.estimated_a) / t.extra_coupon
    return t.merge(pd.read_csv(OUT / "twin_models.csv"), how="left", on="pair")


def test1(t):
    out = {"pairs": len(t), "issuers": int(t.bank.nunique()), "extra_coupon_median": round(t.extra_coupon.median(), 2), "extra_coupon_min": round(t.extra_coupon.min(), 2), "extra_coupon_max": round(t.extra_coupon.max(), 2)}
    m = t.trade.dt.strftime("%Y-%m").to_numpy()
    out["extra_coupon_mean"] = round(t.extra_coupon.mean(), 3)
    out["extra_coupon_mean_95"] = boot(lambda i: t.extra_coupon.to_numpy()[i].mean(), m)
    out["by_maturity"] = {f"{int(k)} years": dict(pairs=len(g), commission=round(g.commission.mean(), 2), extra_coupon=round(g.extra_coupon.mean(), 2)) for k, g in t.groupby(t.years.round())}
    out["share_of_commission_in_the_value"] = round(float(((t.estimated_b - t.estimated_a) * 100 / t.commission).median()), 3)
    return out


def test2(t):
    out = {}
    for name, g in (("up to 3.1 years", t[t.unit_local.notna()]), ("2 years or less", t[t.unit_local.notna() & (t.years < 2.3)])):
        g = g.reset_index(drop=True)
        m = g.trade.dt.strftime("%Y-%m").to_numpy()
        c = g["names"].str.count(r"\+").to_numpy() + 1
        e = {k: (g[f"unit_{k}"] / g.unit_bank - 1).to_numpy() * 100 for k in ("flat", "local", "lsv")}
        out[name] = {"pairs": len(g), "bank_mean": round(g.unit_bank.mean(), 3),
                     **{k: dict(mean=round(g[f"unit_{k}"].mean(), 3), bias_pct=round(v.mean(), 1), bias_95=boot(lambda i: v[i].mean(), m), abs_error_pct=round(np.abs(v).mean(), 1), abs_error_units=round((g[f"unit_{k}"] - g.unit_bank).abs().mean(), 3),
                                corr=round(np.corrcoef(g[f"unit_{k}"], g.unit_bank)[0, 1], 2)) for k, v in e.items()},
                     "bias_pct_by_indices (not in the plan)": {int(j): {k: round(float(v[c == j].mean()), 1) for k, v in e.items()} for j in np.unique(c)},
                     "local_closer_than_lsv": int((np.abs(e["local"]) < np.abs(e["lsv"])).sum()),
                     "lsv_abs_minus_local_abs_95": boot(lambda i: (np.abs(e["lsv"]) - np.abs(e["local"]))[i].mean(), m)}
    return out


def level_removed(t):
    """Not in the plan. Each model is multiplied by one number, so that its average is the banks' average. What is left: does it see which note has more years of coupon?"""
    g = t[t.unit_local.notna()].reset_index(drop=True)
    m, b, rng = g.trade.dt.strftime("%Y-%m").to_numpy(), g.unit_bank.to_numpy(), np.random.default_rng(8)
    u = {"flat": g.unit_flat.to_numpy(), "local": g.unit_local.to_numpy(), "lsv": g.unit_lsv.to_numpy(), "same number for all notes": np.ones(len(g)), "average of the notes of the same length": g.unit_bank.groupby(g.years.round()).transform("mean").to_numpy()}
    err = lambda k, i: 100 * np.abs(u[k][i] / u[k][i].mean() * b[i].mean() / b[i] - 1).mean()
    out = {k: round(err(k, np.arange(len(g))), 1) for k in u}
    for k in ("flat", "lsv"):
        out[f"{k}_minus_local_95"] = boot(lambda i: err(k, i) - err("local", i), m, rng=rng)
    three = g[g.years.round() == 3]
    out["corr_on_3_year_twins"] = {"pairs": len(three), **{k: round(np.corrcoef(three[f"unit_{k}"], three.unit_bank)[0, 1], 2) for k in ("flat", "local", "lsv")}}
    return out


def curves():
    """Treasury rate by maturity, for each trade date."""
    return {pd.Timestamp(day): s.rate for (day, _), s in surfaces().items()}


def table():
    """One row per note: terms, prices and fair coupons."""
    n, p, r = notes(), pd.read_csv(OUT / "prices.csv"), curves()
    b = p[(p.move == 0) & (p.spread == 0)].pivot(index="note", columns="model", values=["price", "fair_coupon", "unit", "life", "loss", "called", "error"])
    b.columns = [f"{a}_{m}" for a, m in b.columns]
    n = n.merge(b.reset_index(), on="note")
    n["rate"] = [100 * float(r[d](max(l, 0.25))) for d, l in zip(n.trade, n.life_local)]
    n["count"] = n["n"]
    return n, p


def ols(y, *x):
    a = np.column_stack([np.ones(len(y)), *x])
    return np.linalg.lstsq(a, y, rcond=None)[0]


def test3(n):
    out = {}
    d = n[n.commission.notna()].reset_index(drop=True)
    m = d.trade.dt.strftime("%Y-%m").to_numpy()
    y, c = (d.coupon - d.rate).to_numpy(), 100 * d.commission.to_numpy()
    out["notes"] = len(d)
    for k in ("flat", "local", "lsv"):
        x = (100 * d[f"fair_coupon_{k}"] - d.rate).to_numpy()
        direct = lambda i: ols(y[i], x[i], c[i])
        def reverse(i):
            b = ols(x[i], y[i], c[i])
            return 1 / b[1]
        i = np.arange(len(d))
        b = direct(i)
        out[k] = dict(slope_direct=round(b[1], 3), direct_95=boot(lambda i: direct(i)[1], m), slope_reverse=round(reverse(i), 3), reverse_95=boot(reverse, m), commission_effect=round(b[2], 3),
                      commission_95=boot(lambda i: direct(i)[2], m), offered=round(d.coupon.mean(), 2), fair=round(100 * d[f"fair_coupon_{k}"].mean(), 2), corr=round(np.corrcoef(x, y)[0, 1], 2))
    return out


def values(n):
    out = {"bank": round(100 * n.estimated.mean(), 2), "issue_price": 100}
    for k in ("flat", "local", "lsv"):
        e = 100 * (n[f"price_{k}"] - n.estimated)
        out[k] = dict(mean=round(100 * n[f"price_{k}"].mean(), 2), minus_bank=round(e.mean(), 2), abs_error=round(e.abs().mean(), 2), abs_error_after_one_constant=round((e - e.median()).abs().mean(), 2), corr=round(np.corrcoef(n[f"price_{k}"], n.estimated)[0, 1], 2),
                      by_indices={int(j): round(100 * (g[f"price_{k}"] - g.estimated).mean(), 2) for j, g in n.groupby("count")})
    return out


def values_level_removed(n):
    """Not in the plan. Same question on the prices of the 124 notes: one constant is removed from each model, its median gap with the banks."""
    m, rng = n.trade.dt.strftime("%Y-%m").to_numpy(), np.random.default_rng(9)
    e = {k: 100 * (n[f"price_{k}"] - n.estimated).to_numpy() for k in ("flat", "local", "lsv")} | {"same number for all notes": -100 * n.estimated.to_numpy()}
    err = lambda k, i: np.abs(e[k][i] - np.median(e[k][i])).mean()
    out = {k: round(err(k, np.arange(len(n))), 2) for k in e}
    for k in ("flat", "lsv"):
        out[f"{k}_minus_local_95"] = boot(lambda i: err(k, i) - err("local", i), m, rng=rng)
    out["one index only"] = {k: round(err(k, np.flatnonzero(n["count"] == 1)), 2) for k in ("flat", "local", "lsv")}
    return out


def spread_for(p, note, target, move=0.0):
    """Bank credit spread, per year, at which the local vol price is the bank's value."""
    g = p[(p.note == note) & (p.model == "local") & (p.move == move)].sort_values("spread")
    if len(g) < 4:
        return np.nan
    f = np.poly1d(np.polyfit(g.spread, g.price, 2))
    try:
        return brentq(lambda s: f(s) - target, -0.06, 0.12)
    except ValueError:
        return np.nan


def funding(n, p):
    n["spread"] = [spread_for(p, a, b) for a, b in zip(n.note, n.estimated)]
    out = {"single_index": n[n["count"] == 1].spread.describe()[["count", "25%", "50%", "75%"]].mul([1, 100, 100, 100]).round(2).to_dict()}
    rows = []
    for _, x in n[n["count"] > 1].iterrows():
        for mv in sorted(p[p.note == x.note].move.unique()):
            c = p[(p.note == x.note) & (p.model == "local") & (p.move == mv)]["corr"].iloc[0]
            rows.append(dict(note=x.note, count=x["count"], move=mv, corr=c, spread=spread_for(p, x.note, x.estimated, mv)))
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "correlation_map.csv", index=False)
    out["several_indices_with_past_correlation"] = m[m.move == 0].spread.describe()[["count", "25%", "50%", "75%"]].mul([1, 100, 100, 100]).round(2).to_dict()
    # correlation that gives the bank's value if the spread is the median one of single-index notes
    s0, imp = n[n["count"] == 1].spread.median(), []
    for k, g in m.groupby("note"):
        g = g.dropna().sort_values("spread")
        past = m[(m.note == k) & (m.move == 0)]["corr"].iloc[0]
        inside = len(g) > 2 and g.spread.min() <= s0 <= g.spread.max()
        imp.append(dict(note=k, past=past, implied=np.interp(s0, g.spread, g["corr"]) if inside else np.nan))
    i = pd.DataFrame(imp)
    out["implied_correlation"] = dict(notes=len(i), solved=int(i.implied.notna().sum()), past=round(i.past.mean(), 3), implied_median=round(i.implied.median(), 3), past_median_same_notes=round(i[i.implied.notna()].past.median(), 3))
    return out


def outcomes(n):
    """What the buyer received, with the prices of the funds that followed."""
    close, total, r, rows = funds(), funds("adjusted_close"), curves(), []
    end = close.dropna().index[-1]
    for _, x in n.iterrows():
        names, got, state = [FUND[u] for u in x["names"].split("+")], 0.0, None
        s0, paid = close.loc[x.trade, names], []
        for i, d in enumerate(pd.Timestamp(v) for v in x.dates.split()):
            if d > end:
                state = "running"
                break
            j = close.index[close.index.searchsorted(d)]
            w = float((close.loc[j, names] / s0).min())
            pay = x.coupon / 100 / x.per_year if w >= x.coupon_barrier / 100 else 0.0
            m = (i + 1) * 12 // x.per_year
            last = i == len(x.dates.split()) - 1
            call = not last and m >= x.first_call and (m - x.first_call) % x.call_every == 0 and w >= x.call / 100
            if last:
                pay += 1 if w >= x.protection / 100 else w
                state = "capital back" if w >= x.protection / 100 else "loss"
            if call:
                pay += 1
                state = "called"
            paid.append(((j - x.trade).days / 365, pay))
            if state:
                break
        row = dict(note=x.note, state=state)
        if state != "running":
            t = paid[-1][0]
            f = lambda y: sum(c * np.exp(-y * u) for u, c in paid) - 1
            row |= dict(life=t, received=sum(c for _, c in paid), yearly=100 * np.expm1(brentq(f, -5, 5)), treasury=100 * np.expm1(float(r[x.trade](max(t, 0.25)))),
                        gain=100 * (sum(c for _, c in paid) - 1), gain_treasury=100 * np.expm1(float(r[x.trade](max(t, 0.25))) * t), gain_spy=100 * (total.spy[j] / total.spy[x.trade] - 1))
        rows.append(row)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "outcomes.csv", index=False)
    d = o[o.state != "running"]
    return dict(finished=len(d), running=int((o.state == "running").sum()), states=d.state.value_counts().to_dict(), life=round(d.life.mean(), 2), life_model=round(n.life_local.mean(), 2), gain=round(d.gain.mean(), 2),
                gain_treasury=round(d.gain_treasury.mean(), 2), gain_spy=round(d.gain_spy.mean(), 2), model_called=round(100 * n.called_local.mean(), 1), model_loss=round(100 * n.loss_local.mean(), 1),
                per_year=round(d.gain.sum() / d.life.sum(), 2), per_year_treasury=round(d.gain_treasury.sum() / d.life.sum(), 2), per_year_spy=round(d.gain_spy.sum() / d.life.sum(), 2))


def main():
    t = twins()
    t.to_csv(OUT / "twins_results.csv", index=False)
    out = {"test 1, twins": test1(t), "test 2, models against banks": test2(t)}
    out["test 2, average level removed (not in the plan)"] = level_removed(t)
    n, p = table()
    out["test 3, coupon against risk"] = test3(n)
    out["value against the bank"] = values(n)
    out["value against the bank, one constant removed (not in the plan)"] = values_level_removed(n)
    out["funding and correlation"] = funding(n, p)
    if (DATA / "options").exists():
        out["what buyers received"] = outcomes(n)
    else:                                                     # the prices of the funds are not in the repository
        out["what buyers received"] = json.loads((OUT / "summary.json").read_text())["what buyers received"]
    n["cost_per_year"] = 100 * (1 - n.estimated) / n.life_local
    out["cost per year of expected life"] = dict(median=round(n.cost_per_year.median(), 2), low=round(n.cost_per_year.quantile(0.1), 2), high=round(n.cost_per_year.quantile(0.9), 2))
    n.drop(columns=["dates"]).to_csv(OUT / "table.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
