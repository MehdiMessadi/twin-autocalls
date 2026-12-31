# Plan

Written on 30 December 2026, after the filings were read and before any note was priced.

## Question

An autocall with a bigger coupon should carry more risk. **Is that what the bigger coupon really pays for?**

## Notes

"Trigger Autocallable Contingent Yield Notes" filed with the SEC from 2016 to 2025: one standard product, issued by many banks. A note is read only if:

- the filing is final, not preliminary, and gives one estimated value;
- every underlying is the S&P 500, the Nasdaq-100, the Russell 2000, or the SPY, QQQ, IWM funds;
- missed coupons are lost (no memory);
- the initial level printed in the filing agrees with the price of the fund on the trade date (within 0.6% of the usual ratio).

Two samples:

- **Twins**, any maturity. Two notes from the same bank, same day, same everything, except the coupon. Found while reading the terms. One is sold with a commission, the other without. 62 pairs.
- **Priced notes**, between 0.9 and 2.3 years, because listed options go no further. Stop rule: fewer than 30 and the subject is dropped. Count: 124 notes, 10 issuers.

## Same rules for every note

- Volatility: SPY, QQQ and IWM options on the trade date, fitted without arbitrage.
- Main model: local volatility. Also: constant volatility and local-stochastic volatility.
- Correlation: daily returns over the year before the trade date.
- Discounting: Treasury yields, no bank credit spread. This makes the note worth more, so it favours the bank.
- Fair coupon: the coupon that makes the note worth the 100 the client pays.

## Test 1: twins, what does a commission cost in coupon?

Difference in coupon against difference in commission. No model is needed.

## Test 2: twins, which model do the banks agree with?

The value of a note is `A + coupon x B`. B is the number of years of coupon the bank expects to pay, discounted. Twins share A and B, so

    B = (difference in estimated value) / (difference in coupon)

This gives the bank's own B, free of its funding rate. Each model gives its B for the same note. The best model has the smallest average absolute error. Twins up to 3.1 years are used; beyond the last listed expiry the volatility is extended, and the result is also given for the twins of 2 years or less.

*Already seen when writing this: the banks' values, so the banks' B. Not seen: the B of any model.*

## Test 3: all priced notes, does extra coupon pay for extra risk?

Regress (offered coupon - Treasury rate) on (fair coupon - Treasury rate) and on the commission, errors grouped by month.

- Slope 1: extra risk is paid in full. Below 1: only a part is paid.
- The fair coupon is measured with error, which alone pulls the slope down. So the reverse regression is run too. The true slope lies between the two.
- **"Only a part is paid" is concluded only if the 95% interval of the higher of the two is below 1.**

## Other results

- Price from each model against the bank's estimated value.
- Notes on two or three indices: all pairs (correlation, funding spread) that give the bank's value. The funding spread comes from single-index notes. One value cannot give two unknowns, so the answer is a line, not a number.
- What the buyers really received, from the prices that followed.

Anything decided after seeing results is marked as such in the README.
