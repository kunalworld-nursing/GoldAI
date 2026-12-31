"""GoldAI historical data import, validation and resampling.

Design rules enforced here (master prompt sections 4 and 16):

* Only real data is loaded.  Nothing in this module synthesises prices.
* Timestamps are converted to UTC and the frame is sorted chronologically
  and never shuffled.  Every downstream consumer receives an index that is
  strictly increasing, which is the precondition for look-ahead-free
  feature and label construction.
* Bad bars are dropped and counted, never silently repaired.
* Gaps are reported, not filled.  Weekend and session breaks are expected
  in FX/metals data; forward filling them would invent prices.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

OHLC = ["open", "high", "low", "close"]
CANON_COLS = ["time", "open", "high", "low", "close", "tick_volume"]
HISTDATA_FMT = "%Y%m%d %H%M%S"


# --------------------------------------------------------------------------
# Report objects
# --------------------------------------------------------------------------
@dataclass
class QualityReport:
    """Everything a reviewer needs to judge whether a dataset is usable."""

    source_files: List[str] = field(default_factory=list)
    source_format: str = ""
    rows_read: int = 0
    rows_kept: int = 0
    duplicates_removed: int = 0
    duplicate_conflicts: int = 0
    invalid_ohlc_removed: int = 0
    nonpositive_price_removed: int = 0
    nan_removed: int = 0
    input_was_sorted: bool = True
    first_bar_utc: Optional[str] = None
    last_bar_utc: Optional[str] = None
    bar_minutes: int = 15
    bars: int = 0
    span_days: float = 0.0
    missing_bars: int = 0
    gap_count: int = 0
    weekend_or_holiday_gaps: int = 0
    session_break_gaps: int = 0
    intraday_missing_gaps: int = 0
    largest_gaps: List[dict] = field(default_factory=list)
    bars_by_weekday: dict = field(default_factory=dict)
    low_coverage_months: List[dict] = field(default_factory=list)
    monthly_bars: List[dict] = field(default_factory=list)
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_lines(self) -> List[str]:
        lines = [
            f"source format        : {self.source_format}",
            f"rows read            : {self.rows_read:,}",
            f"rows kept            : {self.rows_kept:,}",
            f"duplicates removed   : {self.duplicates_removed:,}"
            f" (conflicting: {self.duplicate_conflicts:,})",
            f"invalid OHLC removed : {self.invalid_ohlc_removed:,}",
            f"non-positive removed : {self.nonpositive_price_removed:,}",
            f"NaN removed          : {self.nan_removed:,}",
            f"input already sorted : {self.input_was_sorted}",
            f"first bar (UTC)      : {self.first_bar_utc}",
            f"last bar (UTC)       : {self.last_bar_utc}",
            f"bars ({self.bar_minutes}m)          : {self.bars:,}",
            f"span                 : {self.span_days:,.1f} days",
            f"missing bars         : {self.missing_bars:,} "
            f"(weekend/holiday {self.weekend_or_holiday_gaps}, "
            f"session break {self.session_break_gaps}, "
            f"intraday {self.intraday_missing_gaps})",
            f"price range          : {self.price_min} .. {self.price_max}",
        ]
        for warn in self.warnings:
            lines.append(f"WARNING              : {warn}")
        return lines


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------
def _looks_like_histdata(path: str) -> bool:
    name = os.path.basename(path).upper()
    if name.startswith("DAT_ASCII"):
        return True
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    return ";" in first and first.strip()[:8].isdigit()


def read_histdata_csv(path: str) -> pd.DataFrame:
    """Read a HistData.com ASCII M1 file: ``YYYYMMDD HHMMSS;O;H;L;C;V``."""
    df = pd.read_csv(
        path,
        sep=";",
        header=None,
        names=["time", "open", "high", "low", "close", "volume"],
        dtype={"time": str},
    )
    df["time"] = pd.to_datetime(df["time"], format=HISTDATA_FMT, errors="coerce")
    return df


def read_generic_csv(
    path: str,
    time_col: Optional[str] = None,
    sep: Optional[str] = None,
    dayfirst: bool = False,
) -> pd.DataFrame:
    """Read a broker/export CSV with a header row.

    Accepts any of time/date/datetime/timestamp as the time column and
    open/high/low/close/tick_volume|volume for the rest.  Column names are
    matched case-insensitively.
    """
    head = pd.read_csv(path, sep=sep, nrows=5, engine="python")
    lower = {c.lower().strip(): c for c in head.columns}
    if time_col is None:
        for candidate in ("time", "date", "datetime", "timestamp", "gmt time", "local time"):
            if candidate in lower:
                time_col = lower[candidate]
                break
    if time_col is None:
        raise ValueError(f"{path}: no time column found among {list(head.columns)}")
    vol_col = None
    for candidate in ("tick_volume", "tickvol", "volume", "vol"):
        if candidate in lower:
            vol_col = lower[candidate]
            break
    usecols = [time_col] + [lower[c] for c in OHLC] + ([vol_col] if vol_col else [])
    df = pd.read_csv(path, sep=sep, usecols=usecols, engine="python")
    df = df.rename(columns={time_col: "time", vol_col: "volume"} if vol_col else {time_col: "time"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce", dayfirst=dayfirst)
    if "volume" not in df.columns:
        df["volume"] = 0
    return df


def read_any_csv(path: str, **kwargs) -> Tuple[pd.DataFrame, str]:
    """Read either a HistData file or a generic OHLC CSV."""
    if _looks_like_histdata(path):
        return read_histdata_csv(path), "histdata_ascii_m1"
    return read_generic_csv(path, **kwargs), "generic_csv"


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean_bars(
    df: pd.DataFrame,
    bar_minutes: int = 15,
    source_tz_offset_hours: Optional[float] = None,
    report: Optional[QualityReport] = None,
) -> Tuple[pd.DataFrame, QualityReport]:
    """Validate, sort and convert a raw OHLC frame to UTC.

    ``source_tz_offset_hours`` is how far *behind* UTC the source clock is.
    HistData uses a fixed UTC-5 (EST without DST), so pass ``5``.
    """
    rep = report or QualityReport()
    rep.bar_minutes = bar_minutes
    rep.rows_read = len(df)

    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    before = len(df)
    df = df[df["time"].notna()]
    rep.nan_removed += before - len(df)

    if source_tz_offset_hours:
        df["time"] = df["time"] + pd.Timedelta(hours=float(source_tz_offset_hours))

    for col in OHLC + ["volume"]:
        if col not in df.columns:
            df[col] = np.nan if col != "volume" else 0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Row-level validity.
    finite = np.isfinite(df[OHLC]).all(axis=1)
    rep.nan_removed += int((~finite).sum())
    df = df[finite]

    positive = (df[OHLC] > 0).all(axis=1)
    rep.nonpositive_price_removed += int((~positive).sum())
    df = df[positive]

    hi_ok = df["high"] >= df[["open", "close"]].max(axis=1) - 1e-9
    lo_ok = df["low"] <= df[["open", "close"]].min(axis=1) + 1e-9
    hl_ok = df["high"] >= df["low"]
    valid = hi_ok & lo_ok & hl_ok
    rep.invalid_ohlc_removed += int((~valid).sum())
    df = df[valid]

    rep.input_was_sorted = bool(df["time"].is_monotonic_increasing)

    # Duplicate timestamps: keep the first, count conflicting values.
    dup_mask = df["time"].duplicated(keep="first")
    rep.duplicates_removed = int(dup_mask.sum())
    if rep.duplicates_removed:
        dup_times = df.loc[dup_mask, "time"]
        uniq = df[~dup_mask].set_index("time")
        conflicts = 0
        for ts in dup_times.unique():
            rows = df.loc[df["time"] == ts, OHLC].drop_duplicates()
            if len(rows) > 1:
                conflicts += 1
        rep.duplicate_conflicts = conflicts
    df = df[~dup_mask]

    df = df.sort_values("time", kind="mergesort").reset_index(drop=True)
    rep.rows_kept = len(df)
    if len(df):
        rep.first_bar_utc = df["time"].iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ")
        rep.last_bar_utc = df["time"].iloc[-1].strftime("%Y-%m-%dT%H:%M:%SZ")
        rep.span_days = round(
            (df["time"].iloc[-1] - df["time"].iloc[0]).total_seconds() / 86400.0, 1
        )
        rep.price_min = float(df["low"].min())
        rep.price_max = float(df["high"].max())
    return df.reset_index(drop=True), rep


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------
def resample_ohlc(df: pd.DataFrame, bar_minutes: int = 15) -> pd.DataFrame:
    """Aggregate lower-timeframe bars into ``bar_minutes`` bars.

    ``tick_volume`` in the output is the number of source bars inside each
    bucket.  HistData M1 files carry no real volume, so this count is a
    documented activity proxy - it is never claimed to be exchange volume.
    """
    if df.empty:
        return pd.DataFrame(columns=CANON_COLS)
    out = (
        df.set_index("time")
        .resample(f"{bar_minutes}min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "size"})
        .rename(columns={"volume": "tick_volume"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return out[CANON_COLS]


def detect_gaps(df: pd.DataFrame, bar_minutes: int = 15, top_n: int = 10) -> dict:
    """Find and classify missing bars between consecutive timestamps."""
    if len(df) < 2:
        return {"gap_count": 0, "missing_bars": 0, "largest_gaps": []}
    t = pd.to_datetime(df["time"]).reset_index(drop=True)
    deltas = t.diff().dt.total_seconds().div(60).iloc[1:]
    step = float(bar_minutes)
    gaps = []
    for i, minutes in enumerate(deltas, start=1):
        if minutes > step + 1e-6:
            missing = int(round(minutes / step)) - 1
            if minutes >= 1440:
                kind = "weekend_or_holiday"
            elif minutes >= 60:
                kind = "session_break"
            else:
                kind = "intraday_missing"
            gaps.append(
                {
                    "from": t.iloc[i - 1].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "to": t.iloc[i].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "minutes": float(minutes),
                    "missing_bars": missing,
                    "kind": kind,
                }
            )
    gaps_sorted = sorted(gaps, key=lambda g: g["minutes"], reverse=True)
    return {
        "gap_count": len(gaps),
        "missing_bars": int(sum(g["missing_bars"] for g in gaps)),
        "weekend_or_holiday_gaps": sum(1 for g in gaps if g["kind"] == "weekend_or_holiday"),
        "session_break_gaps": sum(1 for g in gaps if g["kind"] == "session_break"),
        "intraday_missing_gaps": sum(1 for g in gaps if g["kind"] == "intraday_missing"),
        "largest_gaps": gaps_sorted[:top_n],
    }


def monthly_coverage(bars: pd.DataFrame, min_ratio: float = 0.85) -> Tuple[List[dict], List[dict]]:
    """Monthly bar counts plus the months that look under-populated.

    The baseline is the median bars-per-trading-day across all months, so the
    check needs no external trading calendar.  Months below ``min_ratio`` of
    that median are flagged.  A quiet December (holidays) sits around 0.8-0.85
    and stays unflagged; a genuinely thin data patch falls well below it.
    Nothing is ever repaired or filled - the months are only reported.
    """
    if bars.empty:
        return [], []
    df = pd.DataFrame({"time": pd.to_datetime(bars["time"], utc=True)})
    df["month"] = df["time"].dt.strftime("%Y-%m")
    df["day"] = df["time"].dt.strftime("%Y-%m-%d")
    table = []
    for month, group in df.groupby("month"):
        days = group["day"].nunique()
        table.append(
            {
                "month": month,
                "bars": int(len(group)),
                "trading_days": int(days),
                "bars_per_day": round(len(group) / days, 1) if days else 0.0,
            }
        )
    per_day = [row["bars_per_day"] for row in table if row["bars_per_day"] > 0]
    if not per_day:
        return table, []
    median = float(np.median(per_day))
    flagged = []
    for row in table:
        ratio = row["bars_per_day"] / median if median else 0.0
        row["coverage"] = round(ratio, 3)
        if ratio < min_ratio:
            flagged.append(row)
    return table, sorted(flagged, key=lambda r: r["coverage"])


# --------------------------------------------------------------------------
# End-to-end dataset build
# --------------------------------------------------------------------------
def build_m15_dataset(
    raw_paths: Sequence[str],
    out_path: str,
    bar_minutes: int = 15,
    source_tz_offset_hours: Optional[float] = 5,
    report_path: Optional[str] = None,
    generic_csv: bool = False,
) -> Tuple[pd.DataFrame, QualityReport]:
    """Read one or more raw files, clean them, resample and write the CSV."""
    frames = []
    rep = QualityReport(source_files=[os.path.basename(p) for p in raw_paths])
    formats = set()
    for path in raw_paths:
        if generic_csv:
            df, fmt = read_generic_csv(path), "generic_csv"
        else:
            df, fmt = read_any_csv(path)
        formats.add(fmt)
        frames.append(df)
    rep.source_format = "+".join(sorted(formats))
    raw = pd.concat(frames, ignore_index=True)

    cleaned, rep = clean_bars(
        raw,
        bar_minutes=bar_minutes,
        source_tz_offset_hours=source_tz_offset_hours,
        report=rep,
    )
    bars = resample_ohlc(cleaned, bar_minutes=bar_minutes)
    bars["time"] = pd.to_datetime(bars["time"])
    rep.bars = len(bars)

    gaps = detect_gaps(bars, bar_minutes=bar_minutes)
    rep.gap_count = gaps["gap_count"]
    rep.missing_bars = gaps["missing_bars"]
    rep.weekend_or_holiday_gaps = gaps["weekend_or_holiday_gaps"]
    rep.session_break_gaps = gaps["session_break_gaps"]
    rep.intraday_missing_gaps = gaps["intraday_missing_gaps"]
    rep.largest_gaps = gaps["largest_gaps"]

    if len(bars):
        counts = bars["time"].dt.day_name().value_counts().to_dict()
        rep.bars_by_weekday = {k: int(v) for k, v in sorted(counts.items())}
        weekend_bars = int(
            bars["time"].dt.dayofweek.isin([5, 6]).sum()
        )
        rep.monthly_bars, rep.low_coverage_months = monthly_coverage(bars)
        if rep.low_coverage_months:
            rep.warnings.append(
                f"{len(rep.low_coverage_months)} month(s) below 85% of the median "
                f"bars-per-day, worst {rep.low_coverage_months[0]['month']} at "
                f"{rep.low_coverage_months[0]['coverage']:.0%} of median"
            )
        if weekend_bars > 0.02 * len(bars):
            rep.warnings.append(
                f"{weekend_bars} bars fall on Saturday/Sunday; check the source timezone offset"
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out = bars.copy()
    out["time"] = out["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.to_csv(out_path, index=False)

    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(rep.to_dict(), fh, indent=2)
            fh.write("\n")
    return bars, rep


def load_m15_csv(path: str) -> pd.DataFrame:
    """Strict loader for a processed GoldAI M15 CSV.

    Raises on schema problems so that no downstream stage can quietly run on
    a malformed or unsorted file.
    """
    df = pd.read_csv(path)
    missing = [c for c in CANON_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df[CANON_COLS].copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="raise")
    if not df["time"].is_monotonic_increasing:
        raise ValueError(f"{path}: timestamps are not strictly increasing")
    if df["time"].duplicated().any():
        raise ValueError(f"{path}: duplicate timestamps")
    if not np.isfinite(df[OHLC].to_numpy()).all():
        raise ValueError(f"{path}: non-finite prices")
    if (df[OHLC] <= 0).to_numpy().any():
        raise ValueError(f"{path}: non-positive prices")
    return df.reset_index(drop=True)


def assert_no_lookahead(df: pd.DataFrame) -> None:
    """Guard used by later stages: monotonic, unique, UTC timestamps."""
    t = pd.to_datetime(df["time"], utc=True)
    if not t.is_monotonic_increasing:
        raise AssertionError("time index is not increasing - look-ahead risk")
    if t.duplicated().any():
        raise AssertionError("duplicate timestamps - look-ahead risk")
