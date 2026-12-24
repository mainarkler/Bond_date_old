"""Streamlit-independent historical index composition and weights."""
from __future__ import annotations

from datetime import datetime
from copy import deepcopy
from functools import wraps
from threading import RLock
from cachetools import TTLCache, cached
from typing import Iterable, List, Optional, Set, Tuple

import pandas as pd

def _ttl_cache(ttl_seconds: int, maxsize: int = 128):
    cache = TTLCache(maxsize=maxsize, ttl=ttl_seconds)
    lock = RLock()
    def decorate(func):
        @cached(cache=cache, lock=lock)
        def cached_call(*args, **kwargs):
            return func(*args, **kwargs)
        @wraps(func)
        def wrapper(*args, **kwargs):
            return deepcopy(cached_call(*args, **kwargs))
        return wrapper
    return decorate

@_ttl_cache(1800, maxsize=4096)
def ticker_to_isin_cached(ticker: str, request_get) -> Optional[str]:
    secid = str(ticker).strip().upper()
    if not secid:
        return None

    response = request_get(
        "https://iss.moex.com/iss/securities.json",
        params={"q": secid, "iss.meta": "off"},
        timeout=30,
    )
    js = response.json()
    rows = js.get("securities", {}).get("data", [])
    cols = js.get("securities", {}).get("columns", [])
    if not rows or not cols:
        return None

    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return None

    secid_col = "secid" if "secid" in df.columns else "SECID"
    isin_col = "isin" if "isin" in df.columns else "ISIN"
    if secid_col not in df.columns or isin_col not in df.columns:
        return None

    match = df[df[secid_col].astype(str).str.upper() == secid]
    if match.empty:
        return None

    isin = match[isin_col].iloc[0]
    return str(isin).strip().upper() if pd.notna(isin) and str(isin).strip() else None




def _empty_index_weights_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["Date", "ISIN", "Tiker", "Weight"])


def _to_df(block: dict) -> pd.DataFrame:
    if not isinstance(block, dict):
        return pd.DataFrame()

    rows = block.get("data", [])
    cols = block.get("columns", [])
    if not rows or not cols:
        return pd.DataFrame()

    return pd.DataFrame(rows, columns=cols)


def _normalize_snapshot_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame(columns=["Date", "Tiker", "Weight"])

    date_col = "tradedate" if "tradedate" in raw_df.columns else "TRADEDATE"
    weight_col = "weight" if "weight" in raw_df.columns else "WEIGHT"

    if date_col not in raw_df.columns or weight_col not in raw_df.columns:
        return pd.DataFrame(columns=["Date", "Tiker", "Weight"])

    ticker_col = None
    for col in ("ticker", "secid", "shortname", "TICKER", "SECID"):
        if col in raw_df.columns:
            ticker_col = col
            break

    out = pd.DataFrame()
    out["Date"] = pd.to_datetime(raw_df[date_col], errors="coerce")
    if ticker_col is None:
        out["Tiker"] = ""
    else:
        out["Tiker"] = raw_df[ticker_col].astype(str).str.strip().str.upper()

    out["Weight"] = pd.to_numeric(raw_df[weight_col], errors="coerce")
    return out.dropna(subset=["Date", "Weight"])


def _extract_prev_date(cursor_df: pd.DataFrame) -> Optional[pd.Timestamp]:
    if cursor_df.empty:
        return None

    for col in ("PREV_DATE", "prev_date", "PREVDATE", "prevdate"):
        if col in cursor_df.columns:
            prev_value = cursor_df[col].iloc[0]
            prev_dt = pd.to_datetime(prev_value, errors="coerce")
            if pd.notna(prev_dt):
                return prev_dt.normalize()
    return None


def _extract_total_and_pagesize(cursor_df: pd.DataFrame, fetched_count: int) -> Tuple[int, int]:
    if cursor_df.empty:
        return fetched_count, fetched_count

    def _get_int(columns: Tuple[str, ...], default: int) -> int:
        for col in columns:
            if col in cursor_df.columns:
                value = pd.to_numeric(cursor_df[col].iloc[0], errors="coerce")
                if pd.notna(value):
                    return int(value)
        return default

    total = _get_int(("TOTAL", "total"), fetched_count)
    pagesize = _get_int(("PAGESIZE", "pagesize"), max(fetched_count, 1))
    return max(total, fetched_count), max(pagesize, 1)


@_ttl_cache(1800, maxsize=256)
def _fetch_index_snapshot(index_name: str, date_str: str, request_get) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
    url = (
        "https://iss.moex.com/iss/statistics/engines/stock/markets/index/analytics/"
        f"{index_name}.json"
    )

    start = 0
    chunks: List[pd.DataFrame] = []
    prev_date = None
    total = None

    while True:
        response = request_get(
            url,
            timeout=60,
            params={"iss.meta": "off", "limit": 100, "date": date_str, "start": start},
        )
        js = response.json()

        analytics_df = _to_df(js.get("analytics", {}))
        cursor_df = _to_df(js.get("analytics.cursor", {}))

        normalized = _normalize_snapshot_df(analytics_df)
        if not normalized.empty:
            chunks.append(normalized)

        if prev_date is None:
            prev_date = _extract_prev_date(cursor_df)

        fetched_now = len(analytics_df)
        if total is None:
            total, pagesize = _extract_total_and_pagesize(cursor_df, fetched_now)
        else:
            _, pagesize = _extract_total_and_pagesize(cursor_df, fetched_now)

        if fetched_now == 0:
            break

        start += fetched_now
        if start >= total or fetched_now < pagesize:
            break

    if not chunks:
        return pd.DataFrame(columns=["Date", "Tiker", "Weight"]), prev_date

    snapshot_df = pd.concat(chunks, ignore_index=True)
    snapshot_df = snapshot_df.drop_duplicates(subset=["Date", "Tiker"], keep="last")
    return snapshot_df, prev_date




def _parse_manual_dates(raw_dates: str) -> List[pd.Timestamp]:
    if not raw_dates or not raw_dates.strip():
        raise ValueError("Укажите хотя бы одну дату в списке.")

    normalized_tokens = raw_dates.replace(";", "\n").replace(",", "\n")
    dates: List[pd.Timestamp] = []
    invalid_tokens: List[str] = []

    for token in normalized_tokens.splitlines():
        value = token.strip()
        if not value:
            continue
        parsed = pd.to_datetime(value, errors="coerce", dayfirst=True)
        if pd.isna(parsed):
            invalid_tokens.append(value)
            continue
        dates.append(parsed.normalize())

    if invalid_tokens:
        raise ValueError(
            "Не удалось распознать даты: " + ", ".join(invalid_tokens[:5])
        )

    if not dates:
        raise ValueError("Укажите хотя бы одну корректную дату.")

    unique_dates = sorted(set(dates))
    return unique_dates


def _fetch_snapshot_on_or_before(
    request_get,
    index_name: str,
    requested_dt: pd.Timestamp,
    lookback_days: int = 14,
) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
    """Return the nearest available index snapshot on/before a requested date."""
    requested_dt = pd.Timestamp(requested_dt).normalize()
    for offset in range(lookback_days + 1):
        candidate_dt = requested_dt - pd.Timedelta(days=offset)
        snapshot_df, _ = _fetch_index_snapshot(
            index_name=index_name,
            date_str=candidate_dt.strftime("%Y-%m-%d"),
            request_get=request_get,
        )
        if snapshot_df.empty:
            continue

        snapshot_df = snapshot_df.copy()
        snapshot_df["Date"] = pd.to_datetime(snapshot_df["Date"], errors="coerce")
        snapshot_df = snapshot_df.dropna(subset=["Date"])
        if snapshot_df.empty:
            continue

        # Never accept a future snapshot for a historical request.
        eligible = snapshot_df[snapshot_df["Date"].dt.normalize() <= requested_dt]
        if eligible.empty:
            continue

        effective_dt = eligible["Date"].max().normalize()
        day_df = eligible[eligible["Date"].dt.normalize() == effective_dt]
        if not day_df.empty:
            return day_df, effective_dt

    return _empty_index_weights_df(), None


def _collect_index_snapshots(
    request_get,
    index_name: str,
    requested_dates: Iterable[pd.Timestamp],
) -> pd.DataFrame:
    collected: List[pd.DataFrame] = []
    seen_dates: Set[pd.Timestamp] = set()

    for requested_dt in sorted(set(pd.Timestamp(value).normalize() for value in requested_dates)):
        day_df, effective_dt = _fetch_snapshot_on_or_before(
            request_get=request_get,
            index_name=index_name,
            requested_dt=requested_dt,
        )
        if day_df.empty or effective_dt is None or effective_dt in seen_dates:
            continue

        collected.append(day_df)
        seen_dates.add(effective_dt)

    if not collected:
        return _empty_index_weights_df()

    return pd.concat(collected, ignore_index=True).sort_values(
        ["Date", "Tiker"]
    ).reset_index(drop=True)

def fetch_index_weights(
    request_get,
    index_name: str,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    requested_dates: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    index_name = str(index_name).strip().upper()
    if not index_name:
        raise ValueError("Укажите код индекса, например IMOEX")

    if requested_dates is not None:
        parsed_dates = [pd.to_datetime(date_value, errors="coerce") for date_value in requested_dates]
        if any(pd.isna(dt) for dt in parsed_dates):
            raise ValueError("В списке дат есть некорректные значения")

        normalized_dates = [dt.normalize() for dt in parsed_dates]
        df = _collect_index_snapshots(request_get, index_name, normalized_dates)
    else:
        end_dt = pd.to_datetime(date_to if date_to else datetime.today().date(), errors="coerce")
        start_dt = pd.to_datetime(date_from if date_from else end_dt, errors="coerce")

        if pd.isna(start_dt) or pd.isna(end_dt):
            raise ValueError("Некорректные даты периода")

        start_dt = start_dt.normalize()
        end_dt = end_dt.normalize()

        if start_dt > end_dt:
            raise ValueError("Дата 'с' не может быть больше даты 'по'.")

        single_date_mode = start_dt == end_dt

        collected: List[pd.DataFrame] = []
        seen_dates: Set[pd.Timestamp] = set()

        current_dt = end_dt
        while True:
            if current_dt < start_dt and not (single_date_mode and not collected):
                break
            snapshot_df, prev_dt = _fetch_index_snapshot(
                index_name=index_name,
                date_str=current_dt.strftime("%Y-%m-%d"),
                request_get=request_get,
            )

            if snapshot_df.empty:
                if prev_dt is not None and prev_dt < current_dt:
                    current_dt = prev_dt
                    continue
                break

            effective_dt = snapshot_df["Date"].max().normalize()
            if effective_dt < start_dt and not (single_date_mode and not collected):
                break

            if effective_dt not in seen_dates:
                day_df = snapshot_df[snapshot_df["Date"].dt.normalize() == effective_dt]
                if not day_df.empty:
                    collected.append(day_df)
                    seen_dates.add(effective_dt)

            if prev_dt is None or prev_dt >= current_dt:
                break

            current_dt = prev_dt

        if not collected:
            return _empty_index_weights_df()

        df = pd.concat(collected, ignore_index=True)
        if single_date_mode:
            requested_day = start_dt.date()
            same_day_df = df[df["Date"].dt.date == requested_day]
            if same_day_df.empty:
                fallback_day = df["Date"].max().normalize()
                df = df[df["Date"].dt.normalize() == fallback_day]
            else:
                df = same_day_df
        else:
            df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)]

    if df.empty:
        return _empty_index_weights_df()

    df = df.drop_duplicates(subset=["Date", "Tiker"], keep="last")
    df["ISIN"] = df["Tiker"].apply(lambda t: ticker_to_isin_cached(t, request_get))

    out = df[["Date", "ISIN", "Tiker", "Weight"]].copy()
    out["Date"] = out["Date"].dt.date
    out["ISIN"] = out["ISIN"].fillna("")
    return out.sort_values(["Date", "Tiker"]).reset_index(drop=True)


