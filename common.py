"""Paths, prices of the funds, and the volatility surfaces kept on disk."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pricer.market import Rates
from pricer.surface import Surface

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "results"
FUND = {"SPX": "spy", "SPY": "spy", "NDX": "qqq", "QQQ": "qqq", "RUT": "iwm", "IWM": "iwm"}


def rates():
    return Rates(DATA / "treasury.csv")


def funds(column="close"):
    """Daily prices of the three funds."""
    d = {}
    for a in ("spy", "qqq", "iwm"):
        u = pd.read_parquet(DATA / "options" / a / "underlying_prices.parquet")
        d[a] = pd.Series(u[column].astype(float).to_numpy(), index=pd.to_datetime(u.date)).sort_index()
    return pd.DataFrame(d)


def dividend_days():
    """Days when each fund goes ex-dividend, from Yahoo Finance: the option files have none for IWM."""
    d = pd.read_csv(OUT / "dividend_days.csv", parse_dates=["day"])
    return {a: pd.DatetimeIndex(g.day) for a, g in d.groupby("fund")}


def notes():
    return pd.read_csv(OUT / "notes.csv", parse_dates=["trade", "final", "maturity"])


def surfaces():
    """{(day, fund): Surface} from results/surfaces.json, so that prices can be recomputed without the option data."""
    out = {}
    for x in json.loads((OUT / "surfaces.json").read_text()):
        mat, y = np.array(x["rate_t"]), np.array(x["rate"])
        out[(x["day"], x["fund"])] = Surface(x["t"], x["svi"], x["dividend"], lambda t, mat=mat, y=y: np.interp(t, mat, y))
    return out


def dates_of(note):
    """Observation dates in years from the trade date."""
    return tuple((pd.Timestamp(d) - note.trade).days / 365 for d in note.dates.split())
