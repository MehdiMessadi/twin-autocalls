# Twin autocalls

Mehdi Messadi

**Two identical autocalls, same bank, same day. One pays 10% a year, the other 12%. Why?**

An autocall is a note that pays a high coupon, ends early if the index is up, and loses money if the index has fallen too far at the end. A bigger coupon should mean more risk. This project checks what the bigger coupon really pays for, on real notes filed with the US regulator (SEC).

![Twins](results/twins.png)

## Results

**1. A commission of about 2% costs the client about 2 points of coupon every year.**
I found 62 pairs of twins from 9 banks: same index, same barriers, same dates, same day. Only the commission and the coupon differ. The average gap is 2.16 points of coupon a year (95% interval 2.09 to 2.24). It is so large because the notes are short-lived: they are called early, and pay coupons for less than a year on average. The commission is paid once, but recovered over that short life.

**2. On average, the banks expect as many years of coupon as local volatility does. This does not show which model they use.**
Twins also reveal how many years of coupon each bank expects to pay, without knowing anything about its funding or its margin. I compare it with three models on 39 pairs.

| Model | Average gap with the banks | 95% interval | Average error | Error once its level is corrected (not planned) |
|---|---|---|---|---|
| Constant volatility | +35% | +31% to +38% | 35% | 6.1% |
| **Local volatility** | **-1%** | **-4% to +1%** | **7%** | 6.3% |
| Local-stochastic volatility | +12% | +9% to +15% | 12% | 6.5% |

By the rule fixed in advance, local volatility is the closest. But what it gets right is the **average level**. In the last column, each model is multiplied by one number so that its average equals the banks' average. The three are then equally wrong, and the gaps between them are smaller than the noise. For comparison, giving each note the banks' average for its length is wrong by 8.6%. **So these pairs do not show which model best explains the differences between notes.**

![Models](results/models.png)

**3. The notes are worth less than 100, but I cannot say that extra risk is underpaid.**
On 124 notes priced one by one, local volatility gives 97.3 for 100 paid. The banks themselves print 97.8. Does one more point of risk bring one more point of coupon? The answer lies between 0.55 and 0.94, but the interval of the upper value goes from 0.78 to 1.17. It contains 1, so by the rule fixed in advance **this test does not conclude** (121 notes, the commission could not be read on three). Commission is clear here too: each 1% of commission goes with 1.7 points less coupon.

![Coupon](results/coupon.png)

| 124 notes, for 100 paid | Average value | Average distance to the bank's value |
|---|---|---|
| Constant volatility | 100.55 | 2.77 |
| **Local volatility** | **97.29** | **0.78** |
| Local-stochastic volatility | 97.56 | 1.07 |
| The banks | 97.79 | |

The same idea can be tried here (not planned): each model is shifted by one constant, its median gap with the banks. Local volatility is then 0.67 away from the banks, against 0.95 for constant and 1.07 for local-stochastic volatility, and this difference is larger than the noise. It leans towards local volatility, but it is a weaker test than the twins: these values also contain the funding rate and the margin of each bank. On one index only, local and local-stochastic volatility do equally well (0.57 and 0.52).

## One example

Citigroup, 6 May 2020, S&P 500, 2 years, barriers at 70%, called from 6 months if the index is at or above its start.

| | Coupon | Commission | Citigroup's own value |
|---|---|---|---|
| Note A | 10% | 1.50% | 97.36 |
| Note B | 12% | none | 98.81 |

The value of a note is `A + coupon x B`, where B is the number of years of coupon the client can expect. Same risk, so same A and same B:

    B = (98.81 - 97.36) / (12 - 10) = 0.725 year

| | Price of note A | B |
|---|---|---|
| Constant volatility | 101.63 | 0.911 |
| **Local volatility** | **97.52** | **0.693** |
| Local-stochastic volatility | 98.87 | 0.732 |
| **Citigroup** | **97.36** | **0.725** |

And 1.50 / 0.725 = 2.07: the commission alone explains the 2 points of coupon.

Run it in a minute, no download needed: `python demo.py`

## Method

1. **Collect.** 3,856 filings of the same product, "Trigger Autocallable Contingent Yield Notes", 2016 to 2025. A program reads the terms and drops anything it does not fully understand. Every printed index level is checked against the market that day. `results/dropped.csv` says why each filing was dropped.
2. **Volatility.** 272 surfaces from SPY, QQQ and IWM options. These options are American, so each one is inverted with a binomial tree. They are quoted a little after the close of the fund, so the price of the fund at that hour is read in the options themselves (see "Two corrections"). The fit is free of arbitrage where quotes exist. Average error 0.24 volatility points, about the bid-ask half-spread.
3. **Price.** Monte Carlo, 100,000 paths, one step per day, on one index or the worst of two or three. Three models: constant, local (Dupire) and local-stochastic volatility (Heston corrected with particles).
4. **Compare**, with the rules of [PLAN.md](PLAN.md), written before any note was priced.

## Two corrections made after the first results

I decided both after seeing the results. The plan, the samples and the rules of the three tests did not change.

**The meaning of result 2.** I first wrote that the banks' numbers look like local volatility. That was too strong. A model can have the right average and still be wrong on each note, so I removed the average gap of each model and looked at what was left. Nothing separates them on the twins.

**The hour of the quotes.** The funds close at 4:00 pm and their options trade until 4:15 pm. I first used the closing price of the fund with these later option prices. The price of the fund at the hour of the quotes is now read in the options themselves: a call minus a put gives it directly (put-call parity). It differs from the close by 0.08% on average, and by 1.07% at most (9 April 2025). All the surfaces, notes and twins were then computed again.

| Number | Before | After | |
|---|---|---|---|
| Twins, average error, constant volatility | 34.8% | 34.9% | Worse |
| Twins, average error, local volatility | 6.8% | 6.7% | Better |
| Twins, average error, local-stochastic volatility | 12.2% | 12.2% | Same |
| Same errors once the level is corrected | 6.2% / 6.4% / 6.6% | 6.1% / 6.3% / 6.5% | Better |
| Twins of 2 years or less, average gap, local volatility | -1.6% | -1.4% | Better |
| 124 notes, distance to the bank, local-stochastic volatility | 1.08 | 1.07 | Better |
| Test 3, upper value and its interval | 0.943 (0.779 to 1.170) | 0.945 (0.779 to 1.173) | Still contains 1 |
| Example above, price of note A, local volatility (bank: 97.36) | 97.49 | 97.52 | Worse |
| Example above, B, local volatility (bank: 0.725) | 0.695 | 0.693 | Worse |
| Average error of the volatility surfaces | 0.244 point | 0.245 point | Worse |

The new prices change no conclusion. The price of a note moves by 0.03 on average, and by 0.40 at most. The full list is in [changes.csv](results/changes.csv).

## Checks

- Every single-index note was priced again by finite differences: 78 prices, average gap 0.03, largest 0.08, none above three standard errors.
- Local and local-stochastic volatility give back vanilla option prices within half a volatility point.
- Two indices against an exact formula. The worst of twice the same index is that index.
- The call schedule of all 163 priced notes was compared with the filing. Five were wrong and were corrected before pricing. Twelve notes were read in full.
- 18 automatic tests: `python -m pytest -q`

## Assumptions, and how serious each one is

| Assumption | Serious? | Why |
|---|---|---|
| Discounting at Treasury rates, no bank credit spread | Low for results 1 and 2, medium for 3 | Twins cancel it. In result 3 it makes notes worth more, which favours the bank |
| Twins are valued by the bank with the same model and the same funding rate | Medium | Result 2 depends on it. In 84% of pairs the gap in value is within 20% of the commission, which supports it |
| Options on SPY, QQQ, IWM stand for the indices | Low | The funds follow the indices closely |
| Correlation of the past year | Medium | Used on 85 of 124 notes. See below |
| Volatility extended beyond the last listed expiry for 3-year twins | Low | On the 10 twins of 2 years or less, local volatility is also at -1% |
| In the local-stochastic model, the vols of two indices move independently apart from their link through prices | Medium | It may explain part of its gap: +5% on one index, +14% on two (this split was not planned) |
| Price of the fund read in options quoted a little after its close | Low | It moves the average price by less than 0.01 point. On a few dates a dividend comes before the first expiry, so the closing price is kept |
| Payment dates a few days after observation ignored | Low | A few hundredths of a point |

## Limits

- The no-commission notes are sold in advisory accounts, where the client pays a yearly fee instead. **The twin with the bigger coupon is not free**, its cost is elsewhere.
- **The right average does not prove the right model.** Local volatility has the average of the banks, but on the twins it is no better than the others at telling one note from another. Banks do not publish their model.
- UBS sells most of the notes in the sample, as issuer or as distributor.
- The fair coupon depends on the model: 8.0% with constant volatility, 13.1% with local, 12.2% with local-stochastic.
- For notes on several indices, one bank value cannot give both the correlation and the funding spread. [The figure](results/correlation.png) shows all the pairs that work. With the funding spread found on single-index notes, 65 of the 85 notes have a solution, with a median correlation of 0.91, close to the past one (0.89).

## What the buyers received

113 notes are finished: 107 were called, 6 gave the capital back at the end, none lost money. The average gain was 4.7% in 7 months, against 1.4% for Treasuries and 11.6% for the S&P 500 with dividends. This is a period when markets rose almost all the time, so it says nothing about the risk. The model gave about a 12% chance of loss.

## Run it

    pip install -r requirements.txt
    python demo.py            # one pair of twins, one minute
    python -m pytest -q       # tests
    python 4_analyse.py       # all results, from the files in results/
    python 5_figures.py

To start from zero, get the option files and Treasury yields named in `2_surfaces.py`, set `SEC_CONTACT` (the SEC asks for an email), then run `1_collect.py`, `2_surfaces.py`, `3_price.py` and `check.py`. About three hours.

| File | What it does |
|---|---|
| `notes/` | download the filings, read the terms |
| `pricer/` | implied volatility, surface, models, note |
| `results/notes.csv`, `results/twins.csv` | the notes, with a link to each filing |
| `results/surfaces.json` | the fitted volatility surfaces |
| `results/summary.json` | the results of this page |
| `results/changes.csv` | every result that moved with the correction, before and after |
| `results/dividend_days.csv` | the ex-dividend days of each fund |

## Sources

- Filings: [SEC EDGAR](https://www.sec.gov/edgar/search/), form 424B2
- Options and fund prices: [options-dataset-hist](https://github.com/anahatsingh-ui/options-dataset-hist), not redistributed here
- Dividend days of the funds: Yahoo Finance
- Treasury yields: [FRED](https://fred.stlouisfed.org/)
- Methods: Dupire (1994), Gatheral (SVI, 2004), Heston (1993), Guyon and Henry-Labordère (particle method, 2012)

This is a study, not investment advice.
