"""SEC EDGAR: search and download pricing supplements (form 424B2). Slow on purpose, the SEC allows ten requests a second.

The SEC asks every program for a contact. Set it before running: export SEC_CONTACT="you@example.com"
"""
import os
import re
import time
from pathlib import Path

import requests

DOCS = Path(__file__).resolve().parents[1] / "data" / "sec"
SEARCH = "https://efts.sec.gov/LATEST/search-index"


def get(url, **params):
    if not os.environ.get("SEC_CONTACT"):
        raise SystemExit('Set your contact first: export SEC_CONTACT="you@example.com"')
    for k in range(7):
        r = requests.get(url, params=params or None, timeout=90, headers={"User-Agent": "Structured notes study " + os.environ["SEC_CONTACT"]})
        time.sleep(0.2)
        if r.status_code == 200 and not (params and "hits" not in r.text[:400]):
            return r
        time.sleep(1.5 * 2**k)
    raise RuntimeError(f"{r.status_code} for {r.url}: {r.text[:200]}")


def search(text, start, end, limit=None):
    """Filings that contain the words, oldest index first. One dictionary per filing."""
    out, at = [], 0
    while True:
        h = get(SEARCH, q=text, forms="424B2", dateRange="custom", startdt=start, enddt=end, **{"from": at}).json()["hits"]
        for x in h["hits"]:
            s, (acc, name) = x["_source"], x["_id"].split(":")
            out.append({"id": acc, "file": name, "cik": s["ciks"][0].lstrip("0"), "date": s["file_date"], "bank": s["display_names"][0].split("  (")[0], "what": s.get("file_description") or ""})
        at += len(h["hits"])
        if not h["hits"] or at >= h["total"]["value"] or (limit and at >= limit) or at >= 9900:
            return out, h["total"]["value"]


def document(f):
    """HTML of a filing, kept in data/sec."""
    path = DOCS / f"{f['id']}_{re.sub('[^A-Za-z0-9._-]', '_', f['file'])}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(f"https://www.sec.gov/Archives/edgar/data/{f['cik']}/{f['id'].replace('-', '')}/{f['file']}").content)
    return path.read_text(encoding="utf-8", errors="ignore")
