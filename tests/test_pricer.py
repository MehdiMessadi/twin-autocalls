"""Run with: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notes import terms
from pricer import market, models, product
from pricer.surface import Surface, density, svi

R, Q = 0.03, 0.01


def surface(vol=None):
    """A typical index smile, or a flat one."""
    t = np.array([0.1, 0.25, 0.5, 1.0, 2.0])
    if vol:
        p = [(vol**2 * x - 1e-9, 1e-8, 0.0, 0.0, 0.1) for x in t]
    else:
        p = [(0.2 * 0.04 * x + 0.0005, 0.09 * np.sqrt(x) * 0.6, -0.65, 0.02, 0.12 * np.sqrt(x) + 0.05) for x in t]
    return Surface(t, p, np.full(5, Q), lambda x: np.full(np.shape(x), R) if np.ndim(x) else R)


NOTE = product.phoenix(2.0, 4, 0.08, first=6, every=3)
DF = lambda s, n: s.discount(np.array(n.dates))


def test_american_option():
    # early exercise is worthless for a call without dividends, valuable for a put
    e = lambda call, european, q=0.0: market.american(100, 100, 1.0, 0.05, q, 0.2, call, 400, european)
    d1 = (0.05 + 0.02) / 0.2
    assert e(True, True) == pytest.approx(100 * norm.cdf(d1) - 100 * np.exp(-0.05) * norm.cdf(d1 - 0.2), abs=0.02)
    assert e(True, False) == pytest.approx(e(True, True), abs=1e-6)
    assert e(False, False) > e(False, True) + 0.3
    assert market.implied_vol(e(False, False), 100, 100, 1.0, 0.05, 0.0, False) == pytest.approx(0.2, abs=5e-4)


def test_fund_price_is_read_in_the_quotes():
    # the fund closed at 100, then moved to 101 before the options were quoted
    day, t = pd.Timestamp("2024-03-01"), 14 / 365
    rows = [(day + pd.Timedelta(days=14), k, call, t, market.american(101.0, k, t, 0.05, 0.0, 0.2, call)) for k in range(95, 106) for call in (True, False)]
    d = pd.DataFrame(rows, columns=["expiration", "strike", "call", "t", "mid"])
    price = lambda dividend: market.fund_price(d, 100.0, lambda x: 0.05, pd.Timestamp(dividend))
    assert price("2024-03-20") == pytest.approx(101, abs=0.03)
    assert price("2024-03-10") == 100          # a dividend comes before the first expiry: the close is kept


def test_smile_has_no_arbitrage():
    s, k = surface(), np.linspace(-0.8, 0.5, 80)
    assert min(density(p, k).min() for p in s.p) > 0
    assert min((svi(b, k)[0] - svi(a, k)[0]).min() for a, b in zip(s.p, s.p[1:])) > 0


def test_flat_smile_gives_constant_local_vol():
    v = surface(0.2).local_var(np.linspace(-0.5, 0.5, 21), 0.8)
    assert np.allclose(np.sqrt(v), 0.2, atol=1e-3)


@pytest.mark.parametrize("model", ["local", "lsv"])
def test_models_reprice_vanilla_options(model):
    s = surface()
    h = models.Heston(0.03, 2.0, 0.04, 0.6, -0.7)
    t = models.local_table(s, 504)
    if model == "lsv":
        t = models.leverage(t, h)
    p = models.simulate([s], [t], (1.0, 2.0), heston=[h] if model == "lsv" else None, paths=200_000)[:, :, 0]
    for j, x in enumerate((1.0, 2.0)):
        f = s.forward(x)
        for m in (0.7, 0.85, 1.0, 1.1):
            k = np.log(m / f)
            w = s.total(np.array([k]), x)[0]
            exact = models.bs_call(np.array([k]), w)[0]
            vega = norm.pdf(-k / np.sqrt(w[0]) + np.sqrt(w[0]) / 2) * np.sqrt(x)
            assert abs(np.maximum(p[:, j] / f - np.exp(k), 0).mean() - exact) / vega < 0.005      # half a vol point


def test_monte_carlo_equals_finite_differences():
    s = surface()
    n = models.steps(NOTE.dates)[1]
    for flat, table in ((None, models.local_table(s, n)), (s.vol(np.zeros(1), 2.0)[0], models.flat_table(s, 2.0))):
        v = product.value(NOTE, models.simulate([s], [table], NOTE.dates, paths=200_000), DF(s, NOTE))
        assert v.price == pytest.approx(models.pde(NOTE, s, flat=flat), abs=4 * v.error + 4e-4)


def test_two_indices_against_the_exact_formula():
    # one date, constant vol: chance that both finish above the barrier is a bivariate normal probability
    s, v, rho, b = surface(0.2), 0.2, 0.6, 0.8
    n = product.Autocall((1.0,), (False,), 1.0, 1, b, 1.0, 1e-9)
    x = models.simulate([s, s], [models.flat_table(s, 1.0)] * 2, n.dates, [[1, rho], [rho, 1]], paths=200_000)
    d = (np.log(s.forward(1.0) / b) - v * v / 2) / v
    exact = np.exp(-R) * multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([d, d])
    assert product.value(n, x, DF(s, n)).unit == pytest.approx(exact, abs=0.003)


def test_worst_of_twice_the_same_index_is_the_index():
    s = surface()
    t = models.local_table(s, models.steps(NOTE.dates)[1])
    one = product.value(NOTE, models.simulate([s], [t], NOTE.dates), DF(s, NOTE))
    two = product.value(NOTE, models.simulate([s, s], [t, t], NOTE.dates, [[1, 0.999999], [0.999999, 1]]), DF(s, NOTE))
    assert two.price == pytest.approx(one.price, abs=4 * (one.error + two.error))


def test_more_indices_and_less_correlation_mean_less_value():
    s = surface()
    t = models.local_table(s, models.steps(NOTE.dates)[1])
    p = lambda m, r: product.value(NOTE, models.simulate([s] * m, [t] * m, NOTE.dates, np.eye(m) * (1 - r) + r), DF(s, NOTE)).price
    assert p(1, 0) > p(2, 0.9) > p(2, 0.6) > p(3, 0.6)


def test_fair_coupon_brings_the_price_to_target():
    s = surface()
    t = models.local_table(s, models.steps(NOTE.dates)[1])
    v = product.value(NOTE, models.simulate([s], [t], NOTE.dates), DF(s, NOTE))
    assert v.base + v.fair_coupon(1.0) * v.unit == pytest.approx(1.0)


def test_payoff_by_hand():
    n = product.phoenix(1.0, 4, 0.08, first=6, every=3)
    s = np.array([[1.10, 1.05, 9, 9],            # above the start at 3 months but not callable yet, called at 6 months: two coupons
                  [0.65, 0.90, 0.60, 0.75],      # coupons at 6 and 12 months only, capital back
                  [0.65, 0.65, 0.65, 0.60]])     # no coupon, 40% lost
    base, unit, st = product.cashflows(n, s, np.ones(4))
    assert np.allclose(base, [1, 1, 0.6]) and np.allclose(unit, [0.5, 0.5, 0])
    assert st["called"] == pytest.approx(1 / 3) and st["loss"] == pytest.approx(1 / 3)


PAGE = """PRICING SUPPLEMENT Dated May 6, 2020 Some Bank Trigger Autocallable Contingent Yield Notes Linked to the S&P 500 ® Index due May 11, 2022
Trade Date May 6, 2020 Observation Dates Quarterly (callable after six months) Note Offering The Notes are offered at a minimum investment of 100 Notes at $10.00 per Note, and integral multiples of $10.00 in excess thereof.
Underlying Contingent Coupon Rate Initial Level Downside Threshold Coupon Barrier CUSIP
S&P 500 ® Index SPX 10.00% per annum 2,848.42 1,993.89, which is 70% of the Initial Level 1,993.89, which is 70% of the Initial Level 17328
See “Additional Information. The estimated value of the notes on the trade date is $9.736 per note.
Price to Public Underwriting Discount Proceeds to Us Per Note $10.00 $0.15 $9.85 """


def test_terms_are_read():
    n, why = terms.parse(PAGE)
    assert why == "ok" and len(n) == 1
    n = n[0]
    assert (n["names"], n["coupon"], n["protection"], n["per_year"], n["first_call"], n["call_every"]) == ("SPX", 10.0, 70.0, 4, 6, 3)
    assert n["estimated"] == 0.9736 and n["commission"] == 0.015 and len(n["dates"].split()) == 8


def test_coupon_dates_and_call_dates_can_differ():
    page = PAGE.replace("Observation Dates Quarterly (callable after six months)", "Observation Dates** Monthly (see page 4) Call Observation Dates** Quarterly (beginning after 6 months)")
    n = terms.parse(page)[0][0]
    assert (n["per_year"], n["first_call"], n["call_every"]) == (12, 6, 3)
    assert product.call_dates(12, 12, 6, 3) == tuple(m in (6, 9, 12) for m in range(1, 13))


@pytest.mark.parametrize("change, why", [
    (("PRICING SUPPLEMENT Dated", "PRELIMINARY PRICING SUPPLEMENT Dated"), "preliminary"),
    (("S&P 500 ® Index SPX 10.00%", "Euro Index SX5E 10.00%"), "other underlying"),
    (("$9.736 per note", "undefined"), "no single estimated value"),
])
def test_a_doubtful_filing_is_dropped(change, why):
    assert terms.parse(PAGE.replace(*change)) == ([], why)


def test_vega_bump_moves_every_vol_by_the_same_amount():
    s, k = surface(), np.linspace(-0.4, 0.2, 9)
    u = s.shifted(0.01)
    assert np.allclose(u.vol(k, 0.7) - s.vol(k, 0.7), 0.01)
    e, w = 1e-4, lambda x, t: u.total(x, t)[0]
    assert np.allclose(u.total(k, 0.7)[1], (w(k + e, 0.7) - w(k - e, 0.7)) / (2 * e), atol=1e-5)
    assert np.allclose(u.total(k, 0.7)[2], (w(k + e, 0.7) - 2 * w(k, 0.7) + w(k - e, 0.7)) / e**2, atol=1e-3)
    assert np.allclose(u.total(k, 0.7)[3], (w(k, 0.7 + e) - w(k, 0.7 - e)) / (2 * e), atol=1e-4)
