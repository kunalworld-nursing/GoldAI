"""Download free, legal XAUUSD M1 history from HistData.com.

HistData publishes free 1-minute bar quotes for XAUUSD (bid prices) with no
account and no API key.  The site serves each year as a zip behind a POST
form that carries a per-session token, so this module scrapes the token and
submits the form exactly as the browser does.

Source and terms: https://www.histdata.com/free-forex-data/
Data format and known quirks are documented in ``docs/data_sources.md``.

This module only downloads.  It never invents, interpolates or fills data.
"""
from __future__ import annotations

import io
import os
import re
import time
import urllib.parse
import urllib.request
import zipfile
from typing import Iterable, List, Optional

BASE = "https://www.histdata.com"
PAGE = BASE + "/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{year}"
GET = BASE + "/get.php"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def _fetch(url: str, data: Optional[bytes] = None, referer: Optional[str] = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, data=data)
    req.add_header("User-Agent", UA)
    if referer:
        req.add_header("Referer", referer)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_year(year: int, pair: str = "xauusd", out_dir: str = "data/raw", timeout: int = 120) -> str:
    """Download and extract one year of M1 ASCII data.  Returns the CSV path."""
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"DAT_ASCII_{pair.upper()}_M1_{year}.csv")
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 100_000:
        return csv_path

    page = PAGE.format(pair=pair.lower(), year=year)
    html = _fetch(page, timeout=timeout).decode("utf-8", "replace")
    match = re.search(r'id="tk"\s+value="([^"]+)"', html)
    if not match:
        raise RuntimeError(f"HistData token not found for {pair} {year}; site layout may have changed")
    token = match.group(1)
    body = urllib.parse.urlencode(
        {
            "tk": token,
            "date": str(year),
            "datemonth": str(year),
            "platform": "ASCII",
            "timeframe": "M1",
            "fxpair": pair.upper(),
        }
    ).encode()
    blob = _fetch(GET, data=body, referer=page, timeout=timeout)
    if not blob.startswith(b"PK"):
        raise RuntimeError(f"HistData returned {len(blob)} bytes that are not a zip for {year}")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not members:
            raise RuntimeError(f"no CSV inside HistData zip for {year}")
        with zf.open(members[0]) as src, open(csv_path, "wb") as dst:
            dst.write(src.read())
    return csv_path


def download_years(years: Iterable[int], pair: str = "xauusd", out_dir: str = "data/raw", pause: float = 1.0) -> List[str]:
    paths = []
    for year in years:
        paths.append(download_year(year, pair=pair, out_dir=out_dir))
        time.sleep(pause)
    return paths
