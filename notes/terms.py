"""Read the terms of a note in its pricing supplement. A note that is not fully understood is dropped, never guessed."""
import html
import re

import pandas as pd

NAMES = {                                                    # order matters: the funds first, their names contain the index name
    "SPY": r"SPDR\s?®?\s?S\s?&\s?P\s?500\s?®?\s?ETF(?: Trust)?",
    "QQQ": r"(?:Invesco|PowerShares)\s?®?\s?QQQ(?: Trust)?",
    "IWM": r"iShares\s?®?\s?Russell\s?2000\s?®?\s?(?:Index\s?)?(?:ETF|Fund)",
    "SPX": r"S\s?&\s?P\s?500\s?®?\s?Index",
    "NDX": r"N(?:asdaq|ASDAQ)[-\s]100\s?(?:Index)?\s?®?\s?(?:Index)?",
    "RUT": r"Russell\s?2000\s?®?\s?Index",
}
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = MONTH + r"\s+\d{1,2},\s+20\d\d"


def text(s):
    s = re.sub(r"(?is)<(script|style).*?</\1>", "", s)
    s = re.sub(r"(?i)</?(p|div|tr|td|br|h\d|li|table)[^>]*>", "\n", s)
    s = html.unescape(re.sub("<[^>]+>", " ", s)).replace("\xa0", " ").replace("™", "").replace("SM", "")
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s)


def underlyings(s):
    """[(position, ticker)] for each index or fund named in s. A longer name wins over the shorter one inside it."""
    found, taken = [], []
    for k, p in NAMES.items():
        for m in re.finditer(p, s):
            if not any(a <= m.start() < b for a, b in taken):
                taken.append(m.span())
                found.append((m.start(), k))
    return sorted(found)


def number(x):
    return float(x.replace(",", ""))


def commission(flat):
    """Share of the price kept by the seller, from the table "price to public, underwriting discount, proceeds"."""
    if re.search(r"(?i)all sales of the (?:notes|securities) (?:will be|are being|were) made to certain fee-based advisory accounts|will not receive any underwriting discount for any note", flat):
        return 0.0
    for at in re.finditer(r"(?i)(?:underwriting|agent.s|selling) (?:discount|commission|concession)s?|proceeds to", flat):
        x = [number(v) for v in re.findall(r"\$?\s?((?<![\d.,])\d[\d,]*(?:\.\d+)?)(?![\d%])", flat[at.start(): at.start() + 420])]
        for step in (1, 2):                                   # numbers side by side, or total and per-note amounts in turn
            for i in range(len(x) - 2 * step):
                a, b, c = x[i], x[i + step], x[i + 2 * step]
                if a in (10, 100, 1000) and 0 <= b < 0.06 * a and c > 0 and abs(a - b - c) < 1e-6:
                    return round(b / a, 5)
    return None


def parse(s):
    """(list of notes, reason if none). `s` is the text of the filing."""
    flat = re.sub(r"\s+", " ", s)
    if re.search(r"(?i)subject to completion|preliminary pricing supplement|preliminary terms", flat[:5000]):
        return [], "preliminary"
    if re.search(r"(?i)\bmemory (?:coupon|interest|feature)|previously unpaid contingent|contingent coupons? (?:that )?(?:was|were) not (?:previously )?paid", flat):
        return [], "memory coupon"
    if re.search(r"(?i)is not the closing (?:level|price|value)", flat):
        return [], "strike set on another day"
    due = re.search(r"(?i)\bdue (?:on or about |on )?(" + DATE + ")", flat)
    trade = re.search(r"Trade Date\W{0,12}(?:Settlement Date\W{0,12})?(" + DATE + ")", flat)
    if not trade:
        trade = re.search(r"(?i)(?:pricing supplement|dated)\W{0,30}dated\s+(" + DATE + ")", flat[:4000]) or re.search(r"Dated (" + DATE + ")", flat[:4000])
    mat = re.search(r"Maturity Date\W{0,14}(" + DATE + ")", flat)
    if not trade:
        trade = re.search(r"(?i)trade date[^.]{0,170}?(" + DATE + ")", flat)
    if not trade or not (due or mat):
        return [], "dates"
    trade, maturity = pd.Timestamp(trade.group(1)), pd.Timestamp((due or mat).group(1))
    every = sorted({pd.Timestamp(x) for x in re.findall(DATE, flat)} - {pd.Timestamp(y, 1, 1) for y in range(2014, 2035)})
    every = [x for x in every if x.weekday() < 5]
    if not pd.Timedelta(days=200) < maturity - trade < pd.Timedelta(days=4500):
        return [], "dates"

    # the table on the first page: from its heading to the sentence that follows it
    rate = [m for m in re.finditer(r"(\d{1,2}\.\d{1,3})\s?% per annum", flat)]
    head = [m.start() for m in re.finditer(r"(?i)(?:notes?|security|securities) offering", flat)]
    start = next((h for h in head if any(0 < r.start() - h < 1700 for r in rate)), None)
    if start is None:
        return [], "table"
    end = next((m.start() for m in re.finditer(r"See “?\s?“?Additional|The Notes will have|Credit Suisse currently estimates|\*\s?Rounded", flat) if m.start() > start + 300), start + 2500)
    box = flat[start:min(end, start + 3200)]
    first = re.search(r"(?i)coupon\s?rate", box)
    if not first:
        return [], "table"
    head_, body = box[: first.end()], box[first.start():]
    u, r = underlyings(body), list(re.finditer(r"(\d{1,2}\.\d{1,3})\s?% per annum", body))
    if not r:
        return [], "table"
    if not u:                                                 # the name comes before the heading in some layouts
        return [], "other underlying"
    pct = [(m.start(), float(m.group(1))) for m in re.finditer(r"(\d{2,3}(?:\.\d+)?)\s?% of", body)]
    lev = list(re.finditer(r"(?<![\d.,])\$?\s?(\d{1,3}(?:,\d{3})*\.\d{2,4}|\d{3,5}\.\d{2,4})(?!\s?%)(?=\s)", body))
    order = [re.search(p, box, re.I) for p in (r"coupon\s*barriers?", r"downside\s*thresholds?|trigger\s*(?:level|price)s?")]
    has_call = bool(re.search(r"(?i)call\s*threshold", body[:600]))

    # every row must be one we know: as many initial levels (a level not followed by "which is") as names
    seen, rows = set(), []
    for i, (p, k) in enumerate(u):
        if k not in seen:
            seen.add(k)
            rows.append((p, k))
    notes, groups = [], []
    if len(r) == len(rows) and len(rows) > 1:
        groups = [[x] for x in rows]
    elif len(r) == 1:
        groups = [rows]
    else:
        return [], "several notes in one filing"
    start_ = [m for m in lev if not re.match(r"\s?\*?,? ?\(?(?:which|\d+(?:\.\d+)?\s?%|equal)", body[m.end():m.end() + 14])]
    if len(start_) != len(rows):
        return [], f"other underlying"
    n_pct = len(pct) / len(rows)
    if n_pct not in (1, 2, 3):
        return [], "barriers"
    for g, c in zip(groups, r if len(groups) > 1 else [r[0]]):
        bars = []
        for p, k in g:
            i = rows.index((p, k))
            a = [x for _, x in pct[int(i * n_pct): int((i + 1) * n_pct)]]
            bars.append(tuple(a))
        if len(set(bars)) != 1:
            return [], "barriers"
        b = list(bars[0])
        call = b.pop(0) if len(b) == 3 and has_call else 100.0
        if len(b) == 1:
            b = b * 2
        if len(b) != 2 or max(b) > 100:
            return [], "barriers"
        if b[0] != b[1]:
            if not all(order):
                return [], "barriers"
            coupon_barrier, protection = b if order[0].start() < order[1].start() else b[::-1]
        else:
            coupon_barrier = protection = b[0]
        lv = {k: number(start_[rows.index((p, k))].group(1)) for p, k in g}
        notes.append(dict(names="+".join(sorted(lv)), n=len(lv), coupon=float(c.group(1)), call=call, coupon_barrier=coupon_barrier, protection=protection,
                          initial="|".join(f"{lv[k]}" for k in sorted(lv))))

    freq = re.search(r"Observation Dates?\s?[\d*()† ]{0,8}:?\s*(Monthly|Quarterly|Semi-?\s?[Aa]nnual(?:ly)?)", flat) or re.search(r"(?i)\bon a (monthly|quarterly|semi-annual) basis", flat) or re.search(r"(?i)\b(monthly|quarterly|semi-annual) (?:contingent coupon|coupon observation|observation date)", flat)
    if not freq:
        return [], "frequency"
    per_year = {"m": 12, "q": 4, "s": 2}[freq.group(1).lower()[0]]
    word = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "nine": 9, "twelve": 12, "eighteen": 18}
    fc = re.search(r"(?i)callable\s+(?:beginning\s+)?(?:after|beginning)\s+(?:approximately\s+)?(\w+)[\s-]+(month|year)", flat)
    since = re.search(r"(?i)(?:beginning|commencing|starting)(?: on| with)?\W{0,3}(?:approximately )?(?:(\w+) (month|year)s? after|(" + DATE + "))", flat)
    first_call = None
    for m in (fc, since):
        if m and first_call is None:
            g = m.groups()
            if len(g) == 3 and g[2]:
                first_call = round((pd.Timestamp(g[2]) - trade).days / 365.25 * 12)
            elif g[0]:
                v = word.get(g[0].lower(), int(g[0]) if g[0].isdigit() else None)
                first_call = v and v * (12 if g[1].lower() == "year" else 1)
    own = re.search(r"(?i)\b(?:auto)?call observation dates?\W{0,8}(monthly|quarterly|semi-?\s?annual|annual)(?:ly)?(?: \(beginning after (\w+) months)?", flat)
    if own and own.group(2):
        first_call = word.get(own.group(2).lower(), int(own.group(2)) if own.group(2).isdigit() else None)
    c = own or re.search(r"(?i)\b(monthly|quarterly|semi-?\s?annual|annual)(?:ly)? (?:auto|automatic )?(?:call|review) (?:observation )?date", flat)
    call_every = max({"m": 1, "q": 3, "s": 6, "a": 12}[c.group(1).lower()[0]] if c else 0, 12 // per_year)
    first_call = max(first_call or 0, call_every)

    # observation dates: the date printed in the document near each regular date, or the regular date itself
    final = [x for x in every if 2 <= (maturity - x).days <= 9]
    final, n_found = (final[0], 1) if final else (maturity - pd.Timedelta(days=5), 0)
    months = round((final - trade).days / 30.4375 / (12 // per_year)) * (12 // per_year)
    obs = []
    for m in range(12 // per_year, months, 12 // per_year):
        g = final - pd.DateOffset(months=months - m)
        near = [x for x in every if -4 <= (x - g).days <= 5 and x > trade]
        obs.append(near[0] if near else g + pd.offsets.BDay(0))
        n_found += bool(near)
    obs.append(final)

    ev = None
    for m in re.finditer(r"(?i)estimate[sd]?\s+(?:initial\s+)?(?:the\s+)?(?:initial\s+)?value.{0,330}", flat):
        if re.match(r".{0,90}undefined", m.group(0)):
            break
        v = [round(number(x) / unit, 6) for x in re.findall(r"\$\s?(\d[\d,]*\.\d{1,4})", m.group(0)) for unit in (10, 1000, 100) if 0.86 <= number(x) / unit < 0.9995]
        if v:
            ev = v[0]
            break
    if len(notes) > 1:
        ev = None                                             # one value per note, read by hand
    if ev is None:
        return [], "no single estimated value"
    fee = commission(flat)
    for x in notes:
        x.update(trade=trade, final=final, maturity=maturity, years=round((final - trade).days / 365, 3), per_year=per_year, first_call=first_call, call_every=call_every,
                 commission=fee, estimated=ev, dates_printed=n_found, dates=" ".join(f"{x:%Y-%m-%d}" for x in obs))
    return notes, "ok"
