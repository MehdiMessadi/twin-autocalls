"""Step 5. The figures of the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT

BLUE, ORANGE, AQUA, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": INK, "savefig.dpi": 160})


def title(fig, main, sub):
    fig.text(0.012, 0.975, main, fontsize=14, weight="bold", va="top")
    fig.text(0.012, 0.915, sub, fontsize=10, color=SOFT, va="top")


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def twins(t):
    t = t.sort_values(["trade", "bank"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(t))
    ax.vlines(x, t.coupon_a, t.coupon_b, color="#c2c2c2", lw=2, zorder=1)
    ax.scatter(x, t.coupon_b, s=42, color=BLUE, edgecolor="white", lw=1.2, zorder=3, label="Sold without a commission")
    ax.scatter(x, t.coupon_a, s=42, color=ORANGE, edgecolor="white", lw=1.2, zorder=3, label="Sold with a commission")
    y = t.trade.dt.year
    big = [k for k in y.unique() if (y == k).sum() > 1]
    ax.set_xticks([x[y == k].mean() for k in big], [str(k) for k in big])
    ax.tick_params(axis="x", length=0)
    for k in y.unique()[1:]:
        ax.axvline(x[y == k][0] - 0.5, color=GRID, lw=1, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Coupon, % a year")
    ax.set_ylim(5, 13.5)
    ax.legend(frameon=False, loc="upper right", ncol=2, labelcolor=SOFT)
    title(fig, f"Same note, same bank, same day: {t.extra_coupon.median():.1f} points of coupon apart", f"{len(t)} pairs of autocalls that differ only by the coupon and the commission")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.83, bottom=0.08)
    save(fig, "twins.png")


def models(t, s):
    t = t[t.unit_local.notna()]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.6), sharex=True, sharey=True)
    lo, hi = 0.35, 1.5
    for ax, (k, name) in zip(axes, (("flat", "Constant volatility"), ("local", "Local volatility"), ("lsv", "Local-stochastic volatility"))):
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=1.2)
        ax.scatter(t.unit_bank, t[f"unit_{k}"], s=44, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
        e = s["test 2, models against banks"]["up to 3.1 years"][k]
        ax.set_title(name, loc="left", fontsize=11, weight="bold", color=INK, pad=37)
        left = s["test 2, average level removed (not in the plan)"][k]
        ax.text(0, 1.025, f"average error {e['abs_error_pct']:.0f}%\n{left:.1f}% with its average level corrected", transform=ax.transAxes, color=SOFT, fontsize=10)
        ax.set_xlabel("Bank")
    axes[0].set(xlim=(0.38, 1.05), ylim=(lo, hi), ylabel="Model")
    axes[0].text(0.93, 0.86, "equal", color=SOFT, fontsize=9)
    title(fig, "Local volatility is at the banks' level, but no model sorts the notes better", "Years of coupon the client can expect, one dot per pair of twins")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.70, bottom=0.11, wspace=0.08)
    save(fig, "models.png")


def coupon(n):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    top = 100 * n.fair_coupon_local.max() * 1.05
    ax.plot([0, top], [0, top], color="#999999", lw=1.2)
    for k, c, name in ((1, BLUE, "One index"), (2, ORANGE, "Worst of two"), (3, AQUA, "Worst of three")):
        g = n[n["count"] == k]
        ax.scatter(100 * g.fair_coupon_local, g.coupon, s=50, color=c, edgecolor="white", lw=1.2, zorder=3, label=name)
    ax.set(xlabel="Fair coupon, % a year: what the risk is worth (local volatility)", ylabel="Coupon offered, % a year", xlim=(4, top), ylim=(3, 16))
    ax.set_xticks(range(5, 26, 5))
    ax.text(14.0, 14.6, "coupon = risk", color=SOFT, fontsize=10, ha="right")
    ax.legend(frameon=False, loc="upper right", labelcolor=SOFT)
    title(fig, f"Offered {n.coupon.mean():.1f}% on average, when the risk is worth {100 * n.fair_coupon_local.mean():.1f}%", f"{len(n)} autocalls sold from 2016 to 2025. Below the line, the note is worth less than the 100 paid")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.1)
    save(fig, "coupon.png")


def correlation(n, m, single):
    """Pairs that give the bank's value, for a few notes."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ok = [k for k, g in m.groupby("note") if g.spread.notna().sum() >= 4]
    pick = [k for k in ok if n.set_index("note").loc[k, "count"] == 2]
    pick = [pick[int(i)] for i in np.linspace(0, len(pick) - 1, 3)]
    for k, c in zip(pick, (BLUE, ORANGE, AQUA)):
        g, x = m[(m.note == k)].dropna().sort_values("corr"), n.set_index("note").loc[k]
        ax.plot(g["corr"], 100 * g.spread, color=c, lw=2, label=f"{x.bank}, {x.trade[:7]}, {x['names'].replace('+', ' and ')}")
        z = g[g.move == 0]
        ax.scatter(z["corr"], 100 * z.spread, s=70, color=c, edgecolor="white", lw=1.5, zorder=4)
    ax.axhspan(100 * single.quantile(0.25), 100 * single.quantile(0.75), color="#efefef", zorder=0)
    ax.set(xlabel="Correlation between the two indices", ylabel="Bank credit spread, % a year")
    ax.legend(frameon=False, labelcolor=SOFT, loc="best")
    title(fig, "One bank value, many explanations", "Each line: every pair that gives the bank's value. Dot: past correlation. Grey: middle half of spreads found on single-index notes")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.83, bottom=0.11)
    save(fig, "correlation.png")


def main():
    import json
    s = json.loads((OUT / "summary.json").read_text())
    t = pd.read_csv(OUT / "twins_results.csv", parse_dates=["trade"])
    n = pd.read_csv(OUT / "table.csv")
    twins(t)
    models(t, s)
    coupon(n)
    correlation(n, pd.read_csv(OUT / "correlation_map.csv"), n[n["count"] == 1].spread)


if __name__ == "__main__":
    main()
