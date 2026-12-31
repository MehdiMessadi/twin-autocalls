"""Step 1. List the filings, download them, read the terms, keep the clean notes. Output: results/notes.csv and results/dropped.csv

    export SEC_CONTACT="you@example.com"      # the SEC asks for it
    python 1_collect.py                       # about 40 minutes and 1 GB, the SEC limits the speed
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import DATA, FUND, OUT, funds
from notes import edgar, terms

SEARCH = '"Trigger Autocallable Contingent Yield Notes" "S&P 500"'
YEARS, TOLERANCE = (0.9, 2.3), 0.006
ISSUER = {"UBS AG": "UBS", "BARCLAYS": "Barclays", "ROYAL BANK": "Royal Bank of Canada", "MORGAN STANLEY": "Morgan Stanley", "CREDIT SUISSE": "Credit Suisse",
          "CITIGROUP": "Citigroup", "BofA": "Bank of America", "JPM": "JPMorgan", "HSBC": "HSBC", "CANADIAN IMPERIAL": "CIBC", "NOVA SCOTIA": "Scotiabank",
          "GOLDMAN": "Goldman Sachs", "GS Finance": "Goldman Sachs", "DEUTSCHE": "Deutsche Bank", "BANK OF AMERICA": "Bank of America"}


def filings():
    path = DATA / "list.csv"
    if not path.exists():
        rows = []
        for y in range(2016, 2026):
            for a, b in (("01-01", "06-30"), ("07-01", "12-31")):
                rows += edgar.search(SEARCH, f"{y}-{a}", f"{y}-{b}")[0]
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows).drop_duplicates("id").to_csv(path, index=False)
    d = pd.read_csv(path)
    return d[~d.what.fillna("").str.contains("PRELIM|PPS") & ~d.file.str.endswith(".pdf")].to_dict("records")


def read(f):
    try:
        found, why = terms.parse(terms.text(edgar.document(f)))
    except RuntimeError:
        return [], "not available"
    bank = next((v for k, v in ISSUER.items() if k in f["bank"]), f["bank"])
    link = f"https://www.sec.gov/Archives/edgar/data/{f['cik']}/{f['id'].replace('-', '')}/{f['file']}"
    return [{"bank": bank, **x, "filing": link} for x in found], why


def twins(n):
    """Pairs of notes with the same terms, sold the same day by the same bank with a different coupon and a different commission."""
    same = ["bank", "trade", "names", "initial", "call", "coupon_barrier", "protection", "dates", "first_call", "call_every", "maturity"]
    rows = []
    for _, g in n.sort_values("coupon").groupby(same):
        if len(g) == 2 and g.coupon.diff().iloc[1] > 0 and g.commission.notna().all() and g.commission.nunique() == 2:
            a, b = g.iloc[0], g.iloc[1]
            x = a.drop(["coupon", "commission", "estimated", "filing", "dates_printed"]).to_dict()
            rows.append({**x, "coupon_a": a.coupon, "coupon_b": b.coupon, "commission_a": a.commission, "commission_b": b.commission,
                         "estimated_a": a.estimated, "estimated_b": b.estimated, "filing_a": a.filing, "filing_b": b.filing})
    t = pd.DataFrame(rows).sort_values(["trade", "bank"]).reset_index(drop=True)
    t.insert(0, "pair", [f"T{i + 1:02d}" for i in range(len(t))])
    return t


def main():
    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(read, filings()))
    why = Counter(w for _, w in done if w != "ok")
    n = pd.DataFrame([x for found, _ in done for x in found])
    OUT.mkdir(exist_ok=True)

    # the printed level of each index against the fund, the same day
    p, rows = funds(), []
    for i, x in n.iterrows():
        for u, level in zip(x["names"].split("+"), str(x.initial).split("|")):
            rows.append((i, u, x.trade.year, float(level) / p[FUND[u]].get(x.trade, float("nan"))))
    r = pd.DataFrame(rows, columns=["i", "u", "y", "ratio"])
    r["gap"] = (r.ratio / r.groupby(["u", "y"]).ratio.transform("median") - 1).abs()
    good = r.groupby("i").gap.apply(lambda g: g.notna().all() and g.max() < TOLERANCE)
    twins(n[good]).to_csv(OUT / "twins.csv", index=False)
    long = ~n.years.between(*YEARS)
    why["shorter than 0.9 or longer than 2.3 years"] = int(long.sum())
    why["printed level does not match the market that day"] = int((~good & ~long).sum())
    n = n[good & ~long].sort_values(["trade", "bank", "coupon"]).reset_index(drop=True)
    n.insert(0, "note", [f"N{i + 1:03d}" for i in range(len(n))])

    n.to_csv(OUT / "notes.csv", index=False)
    pd.Series(why).sort_values(ascending=False).rename("filings").rename_axis("reason").to_csv(OUT / "dropped.csv")
    print(f"{len(done)} filings, {len(n)} clean notes, {n.bank.nunique()} issuers, {n.trade.nunique()} trade dates")
    print(pd.Series(why).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
