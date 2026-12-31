"""Second opinion on every single-index note: Monte Carlo against finite differences. Output: results/check_pde.csv"""
import pandas as pd

from common import FUND, OUT, notes, surfaces
from importlib import import_module
from pricer import models

terms = import_module("3_price").terms


def main():
    s, p, rows = surfaces(), pd.read_csv(OUT / "prices.csv"), []
    p = p[(p.move == 0) & (p.spread == 0)].set_index(["note", "model"])
    for _, x in notes().iterrows():
        if "+" in x["names"]:
            continue
        surf, note = s[(f"{x.trade:%Y-%m-%d}", FUND[x["names"]])], terms(x, x.coupon)
        flat = surf.vol([0.0], note.dates[-1])[0]
        for m, v in (("flat", models.pde(note, surf, flat=flat)), ("local", models.pde(note, surf))):
            rows.append(dict(note=x.note, model=m, monte_carlo=100 * p.price[(x.note, m)], finite_differences=100 * v, standard_error=100 * p.error[(x.note, m)]))
    d = pd.DataFrame(rows)
    d["gap"] = d.monte_carlo - d.finite_differences
    d.round(4).to_csv(OUT / "check_pde.csv", index=False)
    print(d.groupby("model").gap.agg(["size", "mean", lambda g: g.abs().mean(), lambda g: g.abs().max()]).round(3).to_string())
    print("gaps above three standard errors:", int((d.gap.abs() > 3 * d.standard_error).sum()), "of", len(d))


if __name__ == "__main__":
    main()
