"""Streamlit-independent market, bond, repo and portfolio services.

This module extracts the existing calculation/data logic from app.py. It deliberately
contains no UI framework imports; HTTP handlers call these functions from FastAPI.
"""
from __future__ import annotations

import csv
import math
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from copy import deepcopy
from functools import wraps
from threading import RLock
from cachetools import TTLCache, cached
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import sitecustomize  # noqa: F401 - configure verified Requests CA bundle
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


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

def build_http_session():
    session = requests.Session()
    retry_strategy = Retry(
        total=5,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "python-requests/iss-moex-script"})
    return session


HTTP_SESSION = build_http_session()


def request_get(url: str, timeout: int = 15, params=None):
    response = HTTP_SESSION.get(url, timeout=timeout, params=params)
    response.raise_for_status()
    return response


def request_json(url: str, timeout: int = 15, params=None, attempts: int = 3) -> dict:
    last_exc = None
    for _ in range(max(1, attempts)):
        response = request_get(url, timeout=timeout, params=params)
        try:
            return response.json()
        except ValueError as exc:
            last_exc = exc
            body_preview = (response.text or "")[:200].replace("\n", " ")
            if body_preview:
                continue
    raise RuntimeError(
        f"MOEX ISS вернул не-JSON для {url}. Последняя ошибка: {last_exc}"
    ) from last_exc


def resolve_market_security_profile(identifier: str, market_kind: str) -> dict:
    normalized = identifier.strip().upper()
    if not normalized:
        raise ValueError("Пустой идентификатор")

    direct_rows: list[list[object]] = []
    direct_columns: list[str] = []
    try:
        direct_response = request_get(
            f"https://iss.moex.com/iss/securities/{normalized}.json",
            params={"iss.meta": "off", "iss.only": "securities"},
            timeout=200,
        )
        direct_payload = direct_response.json().get("securities", {})
        direct_rows = direct_payload.get("data", []) or []
        direct_columns = direct_payload.get("columns", []) or []
    except Exception:
        direct_rows = []
        direct_columns = []

    if direct_rows:
        df_direct = pd.DataFrame(direct_rows, columns=direct_columns)
        if "group" in df_direct.columns:
            if market_kind == "shares":
                share_mask = (
                    df_direct["group"].astype(str).str.contains("share|stock|etf", case=False, na=False)
                )
                df_direct = df_direct[share_mask]
            else:
                df_direct = df_direct[df_direct["group"].astype(str).str.contains("bond", case=False, na=False)]
        if not df_direct.empty:
            row = df_direct.iloc[0]
            secid = str(row.get("secid", "")).strip().upper()
            if secid:
                return {
                    "input": identifier,
                    "secid": secid,
                    "isin": str(row.get("isin", "")).strip().upper(),
                    "shortname": str(row.get("shortname", "")).strip(),
                    "emitent_title": str(row.get("emitent_title", "")).strip(),
                }

    if isin_format_valid(normalized):
        try:
            secid_from_isin = isin_to_secid(normalized)
            if secid_from_isin:
                return {
                    "input": identifier,
                    "secid": str(secid_from_isin).strip().upper(),
                    "isin": normalized,
                    "shortname": "",
                    "emitent_title": "",
                }
        except Exception:
            pass

    response = request_get(
        "https://iss.moex.com/iss/securities.json",
        params={"q": normalized, "iss.meta": "off"},
        timeout=200,
    )
    js = response.json()
    df = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
    if df.empty:
        raise ValueError(f"Инструмент '{identifier}' не найден на MOEX")

    if "group" in df.columns:
        if market_kind == "shares":
            df_filtered = df[df["group"].astype(str).str.contains("share|stock|etf", case=False, na=False)]
        else:
            df_filtered = df[df["group"].astype(str).str.contains("bond", case=False, na=False)]
        if not df_filtered.empty:
            df = df_filtered

    if "secid" in df.columns:
        exact_secid = df[df["secid"].astype(str).str.upper() == normalized]
        if not exact_secid.empty:
            row = exact_secid.iloc[0]
        elif "isin" in df.columns:
            exact_isin = df[df["isin"].astype(str).str.upper() == normalized]
            row = exact_isin.iloc[0] if not exact_isin.empty else df.iloc[0]
        else:
            row = df.iloc[0]
    else:
        row = df.iloc[0]

    secid = str(row.get("secid", "")).strip().upper()
    if not secid:
        raise ValueError(f"Не удалось определить SECID для '{identifier}'")

    return {
        "input": identifier,
        "secid": secid,
        "isin": str(row.get("isin", "")).strip().upper(),
        "shortname": str(row.get("shortname", "")).strip(),
        "emitent_title": str(row.get("emitent_title", "")).strip(),
    }


def load_market_history_values(secid: str, market_kind: str, start_date: str, end_date: str) -> pd.DataFrame:
    start = 0
    all_rows = []
    columns = []
    while True:
        url = f"https://iss.moex.com/iss/history/engines/stock/markets/{market_kind}/securities/{secid}.json"
        response = request_get(
            url,
            params={
                "from": start_date,
                "till": end_date,
                "start": start,
                "iss.only": "history",
                "iss.meta": "off",
                "history.columns": "TRADEDATE,VALUE,NUMTRADES,VOLUME,BOARDID,SHORTNAME,SECID",
            },
            timeout=200,
        )
        payload = response.json().get("history", {})
        rows = payload.get("data", [])
        columns = payload.get("columns", columns)
        if not rows:
            break
        all_rows.extend(rows)
        start += len(rows)

    if not all_rows:
        return pd.DataFrame(columns=["TRADEDATE", "VALUE", "NUMTRADES", "VOLUME", "SECID", "SHORTNAME"])

    df = pd.DataFrame(all_rows, columns=columns)
    for col in ["VALUE", "NUMTRADES", "VOLUME"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce")
    df = df.dropna(subset=["TRADEDATE"])

    agg = (
        df.groupby(["TRADEDATE", "SECID", "SHORTNAME"], as_index=False)
        .agg(VALUE=("VALUE", "sum"), NUMTRADES=("NUMTRADES", "sum"), VOLUME=("VOLUME", "sum"))
        .sort_values(["TRADEDATE", "SECID"])
    )
    return agg


def load_market_wide_history_values(market_kind: str, start_date: str, end_date: str) -> pd.DataFrame:
    boards: list[str] = []
    try:
        boards_response = request_get(
            f"https://iss.moex.com/iss/history/engines/stock/markets/{market_kind}/boards.json",
            params={"iss.meta": "off", "iss.only": "boards", "boards.columns": "boardid,is_traded"},
            timeout=200,
        )
        boards_payload = boards_response.json().get("boards", {})
        boards_df = pd.DataFrame(boards_payload.get("data", []), columns=boards_payload.get("columns", []))
        if not boards_df.empty and "boardid" in boards_df.columns:
            if "is_traded" in boards_df.columns:
                boards_df["is_traded"] = pd.to_numeric(boards_df["is_traded"], errors="coerce").fillna(0)
                boards_df = boards_df[boards_df["is_traded"] > 0]
            boards = [
                str(board).strip().upper()
                for board in boards_df["boardid"].tolist()
                if str(board).strip()
            ]
    except Exception:
        boards = []

    if not boards:
        boards = ["TQBR"] if market_kind == "shares" else ["TQCB"]

    # The board-wide securities endpoint ignores from/till and returns only the
    # latest trading day. Iterate over each calendar day in the range using the
    # `date` param so the full period is covered.
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    trading_days = [d.strftime("%Y-%m-%d") for d in date_range]

    all_rows: list[list[object]] = []
    columns: list[str] = []
    for board in boards:
        for day in trading_days:
            start = 0
            while True:
                url = (
                    f"https://iss.moex.com/iss/history/engines/stock/markets/{market_kind}/"
                    f"boards/{board}/securities.json"
                )
                response = request_get(
                    url,
                    params={
                        "date": day,
                        "start": start,
                        "iss.only": "history",
                        "iss.meta": "off",
                        "history.columns": "TRADEDATE,VALUE,NUMTRADES,VOLUME,SHORTNAME,SECID,BOARDID",
                    },
                    timeout=200,
                )
                payload = response.json().get("history", {})
                rows = payload.get("data", [])
                columns = payload.get("columns", columns)
                if not rows:
                    break
                all_rows.extend(rows)
                start += len(rows)

    if not all_rows:
        return pd.DataFrame(columns=["TRADEDATE", "VALUE", "NUMTRADES", "VOLUME", "SECID", "SHORTNAME"])

    df = pd.DataFrame(all_rows, columns=columns)
    for col in ["VALUE", "NUMTRADES", "VOLUME"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce")
    df = df.dropna(subset=["TRADEDATE"])

    return (
        df.groupby(["TRADEDATE", "SECID", "SHORTNAME"], as_index=False)
        .agg(VALUE=("VALUE", "sum"), NUMTRADES=("NUMTRADES", "sum"), VOLUME=("VOLUME", "sum"))
        .sort_values(["TRADEDATE", "SECID"])
    )


def load_security_emitents_map(market_kind: str) -> pd.DataFrame:
    start = 0
    rows_all = []
    columns = []

    while True:
        response = request_get(
            "https://iss.moex.com/iss/securities.json",
            params={
                "start": start,
                "iss.meta": "off",
                "iss.only": "securities",
                "securities.columns": "secid,group,emitent_title",
            },
            timeout=200,
        )
        payload = response.json().get("securities", {})
        rows = payload.get("data", [])
        columns = payload.get("columns", columns)
        if not rows:
            break
        rows_all.extend(rows)
        start += len(rows)

    if not rows_all:
        return pd.DataFrame(columns=["SECID", "EMITENT_TITLE"])

    df = pd.DataFrame(rows_all, columns=columns)
    if "group" in df.columns:
        if market_kind == "shares":
            df = df[df["group"].astype(str).str.contains("share", case=False, na=False)]
        else:
            df = df[df["group"].astype(str).str.contains("bond", case=False, na=False)]
    if df.empty:
        return pd.DataFrame(columns=["SECID", "EMITENT_TITLE"])

    df = df.rename(columns={"secid": "SECID", "emitent_title": "EMITENT_TITLE"})
    df["SECID"] = df["SECID"].astype(str).str.upper()
    df["EMITENT_TITLE"] = df["EMITENT_TITLE"].astype(str).replace("nan", "", regex=False)
    return df[["SECID", "EMITENT_TITLE"]].drop_duplicates(subset=["SECID"])


def normalize_emitent_title(value: str) -> str:
    title = str(value or "").strip()
    return title if title else "Не указан"


def calculate_turnover_liquidity_stats(history_df: pd.DataFrame) -> pd.DataFrame:
    if history_df.empty:
        return pd.DataFrame(columns=["SECID", "ADTV", "MDTV", "SIGMA"])

    work_df = history_df.copy()
    work_df["VALUE"] = pd.to_numeric(work_df["VALUE"], errors="coerce").fillna(0.0)

    return (
        work_df.groupby("SECID", as_index=False)
        .agg(ADTV=("VALUE", "mean"), MDTV=("VALUE", "median"), SIGMA=("VALUE", "std"))
        .fillna(0.0)
    )


def load_turnover_components_via_iss(
    secid: str,
    market_kind: str,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    boards_js = request_json(
        f"https://iss.moex.com/iss/securities/{secid}/boards.json",
        params={"iss.meta": "off"},
        timeout=200,
    )
    boards_df = pd.DataFrame(boards_js["boards"]["data"], columns=boards_js["boards"]["columns"])
    if boards_df.empty:
        empty_daily = pd.DataFrame(columns=["SECID", "TRADEDATE", "REGULAR", "SPEQ", "NDM", "TOTAL_TRADES"])
        return empty_daily, {"TOTAL_regular": 0.0, "TOTAL_SPEQ": 0.0, "TOTAL_NDM": 0.0, "TOTAL_all": 0.0}
    boards_df = boards_df[boards_df["is_traded"] == 1].copy()
    regular_boards = boards_df[
        (boards_df["market"].astype(str) == market_kind)
        & (boards_df["boardid"].astype(str).str.upper() != "SPEQ")
    ][["boardid"]].drop_duplicates()
    speq_boards = boards_df[boards_df["boardid"].astype(str).str.upper() == "SPEQ"][["boardid"]].drop_duplicates()
    ndm_boards = boards_df[
        boards_df["market"].astype(str).str.contains("ndm", case=False, na=False)
    ][["boardid"]].drop_duplicates()

    def load_category(board_pairs: pd.DataFrame, category_name: str) -> pd.DataFrame:
        cat_rows = []
        for row in board_pairs.itertuples(index=False):
            start = 0
            while True:
                payload = request_json(
                    f"https://iss.moex.com/iss/history/engines/stock/markets/{market_kind}/securities/{secid}.json",
                    params={
                        "from": start_date,
                        "till": end_date,
                        "start": start,
                        "iss.only": "history",
                        "iss.meta": "off",
                        "history.columns": "TRADEDATE,BOARDID,VALUE",
                    },
                    timeout=200,
                ).get("history", {})
                data = payload.get("data", [])
                cols = payload.get("columns", [])
                if not data:
                    break

                df_part = pd.DataFrame(data, columns=cols)
                if "BOARDID" in df_part.columns:
                    df_part = df_part[df_part["BOARDID"].astype(str).str.upper() == str(row.boardid).upper()]
                if not df_part.empty and {"TRADEDATE", "VALUE"}.issubset(df_part.columns):
                    df_part = df_part[["TRADEDATE", "VALUE"]].copy()
                    df_part[category_name] = pd.to_numeric(df_part["VALUE"], errors="coerce").fillna(0.0)
                    cat_rows.append(df_part[["TRADEDATE", category_name]])
                start += len(data)

        if not cat_rows:
            return pd.DataFrame(columns=["TRADEDATE", category_name])
        cat_df = pd.concat(cat_rows, ignore_index=True)
        return cat_df.groupby("TRADEDATE", as_index=False)[category_name].sum()

    reg_df = load_category(regular_boards, "REGULAR")
    speq_df = load_category(speq_boards, "SPEQ")
    ndm_df = load_category(ndm_boards, "NDM")

    all_dates = pd.DataFrame(columns=["TRADEDATE"])
    for frame in [reg_df, speq_df, ndm_df]:
        if not frame.empty:
            all_dates = pd.concat([all_dates, frame[["TRADEDATE"]]], ignore_index=True)

    if all_dates.empty:
        daily_df = pd.DataFrame(columns=["SECID", "TRADEDATE", "REGULAR", "SPEQ", "NDM", "TOTAL_TRADES"])
    else:
        daily_df = all_dates.drop_duplicates().merge(reg_df, on="TRADEDATE", how="left")
        daily_df = daily_df.merge(speq_df, on="TRADEDATE", how="left")
        daily_df = daily_df.merge(ndm_df, on="TRADEDATE", how="left")
        daily_df[["REGULAR", "SPEQ", "NDM"]] = daily_df[["REGULAR", "SPEQ", "NDM"]].fillna(0.0)
        daily_df["TOTAL_TRADES"] = daily_df[["REGULAR", "SPEQ", "NDM"]].sum(axis=1)
        daily_df.insert(0, "SECID", secid)

    total_regular = float(pd.to_numeric(daily_df.get("REGULAR", 0.0), errors="coerce").sum()) if not daily_df.empty else 0.0
    total_speq = float(pd.to_numeric(daily_df.get("SPEQ", 0.0), errors="coerce").sum()) if not daily_df.empty else 0.0
    total_ndm = float(pd.to_numeric(daily_df.get("NDM", 0.0), errors="coerce").sum()) if not daily_df.empty else 0.0

    totals = {
        "TOTAL_regular": total_regular,
        "TOTAL_SPEQ": total_speq,
        "TOTAL_NDM": total_ndm,
        "TOTAL_all": total_regular + total_speq + total_ndm,
    }
    return daily_df, totals


# ---------------------------
# Sell_stres helpers (Share)
# ---------------------------
BASE_HISTORY_URL = (
    "https://iss.moex.com/iss/history/engines/stock/markets/shares/securities"
)


def isin_to_secid(isin: str) -> str:
    params = {"q": isin, "iss.meta": "off"}
    response = request_get("https://iss.moex.com/iss/securities.json", params=params, timeout=200)
    js = response.json()
    df = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
    df = df[df["isin"] == isin]
    if df.empty:
        raise ValueError(f"ISIN {isin} не найден на MOEX")
    return df["secid"].iloc[0]


def resolve_share_identifier_to_isin(identifier: str) -> str | None:
    normalized = identifier.strip().upper()
    if not normalized:
        return None
    if isin_format_valid(normalized) and isin_checksum_valid(normalized):
        return normalized

    params = {"q": normalized, "iss.meta": "off"}
    response = request_get("https://iss.moex.com/iss/securities.json", params=params, timeout=200)
    js = response.json()
    df = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
    if df.empty or "isin" not in df.columns:
        return None

    if "secid" in df.columns:
        exact_secid = df[df["secid"].astype(str).str.upper() == normalized]
        exact_secid = exact_secid[exact_secid["isin"].notna() & (exact_secid["isin"].astype(str).str.strip() != "")]
        if not exact_secid.empty:
            return str(exact_secid.iloc[0]["isin"]).strip().upper()

    with_isin = df[df["isin"].notna() & (df["isin"].astype(str).str.strip() != "")]
    if with_isin.empty:
        return None
    return str(with_isin.iloc[0]["isin"]).strip().upper()


def resolve_identifier_to_secid(identifier: str) -> str | None:
    normalized = identifier.strip().upper()
    if not normalized:
        return None
    if isin_format_valid(normalized) and isin_checksum_valid(normalized):
        return isin_to_secid(normalized)

    params = {"q": normalized, "iss.meta": "off"}
    response = request_get("https://iss.moex.com/iss/securities.json", params=params, timeout=200)
    js = response.json()
    df = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
    if df.empty or "secid" not in df.columns:
        return None

    exact = df[df["secid"].astype(str).str.upper() == normalized]
    if not exact.empty:
        return str(exact.iloc[0]["secid"]).strip().upper()

    with_secid = df[df["secid"].notna() & (df["secid"].astype(str).str.strip() != "")]
    if with_secid.empty:
        return None
    return str(with_secid.iloc[0]["secid"]).strip().upper()


def load_moex_history(secid: str) -> pd.DataFrame:
    start = 0
    all_rows = []
    while True:
        url = f"{BASE_HISTORY_URL}/{secid}.json"
        response = request_get(url, params={"start": start}, timeout=200)
        js = response.json()
        rows = js["history"]["data"]
        cols = js["history"]["columns"]
        if not rows:
            break
        all_rows.extend(rows)
        start += len(rows)
    return pd.DataFrame(all_rows, columns=cols)


def build_q_vector(mode: str, q_max: int, q_step: int = 10_000, q_points: int = 200) -> np.ndarray:
    q_max = int(q_max)
    if q_max <= 0:
        raise ValueError("Q должен быть положительным")
    if mode == "linear":
        return np.arange(1, q_max + q_step, q_step, dtype=np.int64)
    if mode == "log":
        q = np.logspace(0, np.log10(q_max), q_points)
        return np.unique(np.round(q).astype(np.int64))
    raise ValueError("Режим Q должен быть 'linear' или 'log'")


def calculate_share_delta_p(
    isin: str,
    c_value: float,
    date_from: str,
    q_values: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    secid = isin_to_secid(isin)
    df = load_moex_history(secid)
    df = df[["TRADEDATE", "SECID", "HIGH", "LOW", "CLOSE", "VALUE"]].copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
    num_cols = ["HIGH", "LOW", "CLOSE", "VALUE"]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

    date_from_dt = pd.to_datetime(date_from)
    date_to_dt = pd.to_datetime(datetime.now().date() - timedelta(days=1))
    df = df[(df["TRADEDATE"] >= date_from_dt) & (df["TRADEDATE"] <= date_to_dt)].dropna(
        subset=num_cols
    )
    if df.empty:
        raise ValueError("Нет данных после фильтрации по датам")

    df_day = (
        df.groupby(["TRADEDATE", "SECID"], as_index=False)
        .agg(
            HIGH=("HIGH", "mean"),
            LOW=("LOW", "mean"),
            CLOSE=("CLOSE", "mean"),
            VALUE=("VALUE", "sum"),
        )
        .sort_values("TRADEDATE")
    )
    t_len = len(df_day)
    if t_len == 0:
        raise ValueError("Пустой период наблюдений")

    sigma = np.sqrt(((df_day["HIGH"] - df_day["LOW"]) / df_day["CLOSE"]).sum() / t_len)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"Некорректное σ = {sigma}")

    mdtv = np.median(df_day["VALUE"])
    if not np.isfinite(mdtv) or mdtv <= 0:
        raise ValueError(f"Некорректный MDTV = {mdtv}")

    delta_p = c_value * sigma * np.sqrt(q_values / mdtv)
    result = pd.DataFrame({"Q": q_values, "DeltaP": delta_p})
    meta = {
        "ISIN": isin,
        "T": t_len,
        "Sigma": float(sigma),
        "MDTV": float(mdtv),
    }
    return result, meta


def generate_q(mode: str, q_max: int, points: int) -> np.ndarray:
    if q_max < 1:
        raise ValueError("Q_MAX должен быть ≥ 1")
    if points < 1:
        raise ValueError("Q_POINTS должен быть ≥ 1")
    if mode == "linear":
        return np.linspace(1, q_max, points)
    if mode == "log":
        return np.logspace(np.log10(1), np.log10(q_max), points)
    raise ValueError("Q_MODE должен быть 'linear' или 'log'")


def load_bond_history(secid: str) -> pd.DataFrame:
    start = 0
    rows_all = []
    while True:
        url = (
            "https://iss.moex.com/iss/history/engines/stock/markets/bonds/securities/"
            f"{secid}.json"
        )
        response = request_get(url, params={"start": start, "iss.meta": "off"}, timeout=200)
        js = response.json()
        rows = js.get("history", {}).get("data", [])
        cols = js.get("history", {}).get("columns", [])
        if not rows:
            break
        rows_all.extend(rows)
        start += len(rows)
    return pd.DataFrame(rows_all, columns=cols)


def load_bond_yield_data(secid: str) -> pd.DataFrame:
    url = (
        "https://iss.moex.com/iss/engines/stock/markets/bonds/"
        f"securities/{secid}/marketdata_yields.json"
    )
    response = request_get(url, params={"iss.meta": "off"}, timeout=200)
    js = response.json()
    if "marketdata_yields" not in js:
        raise ValueError("Нет блока marketdata_yields")
    df = pd.DataFrame(
        js["marketdata_yields"]["data"],
        columns=js["marketdata_yields"]["columns"],
    )
    for col in ["PRICE", "DURATIONWAPRICE", "EFFECTIVEYIELDWAPRICE"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["PRICE", "DURATIONWAPRICE", "EFFECTIVEYIELDWAPRICE"])


def calculate_bond_delta_p(
    secid: str,
    c_value: float,
    date_from: str,
    date_to: str,
    q_mode: str,
    q_max: int,
    q_points: int = 50,
) -> tuple[pd.DataFrame, dict]:
    df_hist = load_bond_history(secid)
    df_yield = load_bond_yield_data(secid)
    if df_yield.empty:
        raise ValueError("Нет данных marketdata_yields для расчёта ΔP")

    df_hist["TRADEDATE"] = pd.to_datetime(df_hist["TRADEDATE"])
    df_hist = df_hist[
        (df_hist["TRADEDATE"] >= pd.to_datetime(date_from))
        & (df_hist["TRADEDATE"] <= pd.to_datetime(date_to))
    ]
    df_hist = df_hist[["TRADEDATE", "HIGH", "LOW", "CLOSE", "VALUE"]]
    df_hist[["HIGH", "LOW", "CLOSE", "VALUE"]] = df_hist[
        ["HIGH", "LOW", "CLOSE", "VALUE"]
    ].apply(pd.to_numeric, errors="coerce")
    df_hist = df_hist.dropna()
    if df_hist.empty:
        raise ValueError("Нет данных для расчёта σy")

    df_day = (
        df_hist.groupby("TRADEDATE", as_index=False)
        .agg({"HIGH": "mean", "LOW": "mean", "CLOSE": "mean", "VALUE": "sum"})
        .sort_values("TRADEDATE")
    )
    t_len = len(df_day)
    if t_len == 0:
        raise ValueError("Пустой период наблюдений")

    sigma_y = ((df_day["HIGH"] - df_day["LOW"]) / df_day["CLOSE"]).sum() / t_len
    mdtv = np.median(df_day["VALUE"])
    if not np.isfinite(sigma_y) or sigma_y <= 0:
        raise ValueError("Некорректный σy")
    if not np.isfinite(mdtv) or mdtv <= 0:
        raise ValueError(f"Некорректный MDTV = {mdtv}")

    q_vec = generate_q(q_mode, q_max, q_points)
    delta_y = c_value * sigma_y * np.sqrt(q_vec / mdtv)

    last = df_yield.iloc[-1]
    price = float(last["PRICE"])
    ytm = float(last["EFFECTIVEYIELDWAPRICE"]) / 100
    duration = float(last["DURATIONWAPRICE"]) / 364
    dmod = duration / (1 + ytm)

    delta_p = dmod * price * delta_y
    delta_p_pct = delta_p / price

    result = pd.DataFrame({"Q": q_vec, "DeltaP_pct": delta_p_pct})
    meta = {
        "ISIN": secid,
        "T": t_len,
        "SigmaY": float(sigma_y),
        "MDTV": float(mdtv),
        "Price": price,
        "YTM": ytm,
        "Dmod": dmod,
    }
    return result, meta


def parse_number(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        cleaned = str(value).strip().replace(" ", "").replace(",", ".")
        if cleaned == "":
            return None
        return float(cleaned)
    except Exception:
        return None


def extract_secid_shortname(row):
    if isinstance(row, dict):
        secid = row.get("SECID") or row.get("secid") or ""
        shortname = row.get("SHORTNAME") or row.get("shortname") or ""
        return secid, shortname
    if isinstance(row, (list, tuple)):
        secid = row[0] if len(row) > 0 else ""
        shortname = row[1] if len(row) > 1 else ""
        return secid, shortname
    return "", ""


@_ttl_cache(3600, maxsize=4)
def fetch_forts_securities():
    url = "https://iss.moex.com/iss/engines/futures/markets/forts/securities.xml"
    params = {
        "iss.meta": "off",
        "iss.only": "securities",
        "securities.columns": "SECID,SHORTNAME",
    }
    r = request_get(url, timeout=200, params=params)
    xml_content = r.content.decode("utf-8", errors="ignore")
    xml_content = re.sub(r'\sxmlns="[^"]+"', "", xml_content, count=1)
    root = ET.fromstring(xml_content)
    rows = []
    for el in root.iter():
        if el.tag.lower().endswith("row"):
            secid = el.attrib.get("SECID") or ""
            shortname = el.attrib.get("SHORTNAME") or ""
            if secid or shortname:
                rows.append([secid, shortname])
    return rows


@_ttl_cache(3600, maxsize=4)
def fetch_forts_secid_map():
    rows = fetch_forts_securities()
    mapping = {}
    for row in rows:
        secid, shortname = extract_secid_shortname(row)
        if shortname:
            mapping[str(shortname).upper()] = secid
    return mapping


def normalize_trade_key(value: str) -> str:
    if not value:
        return ""
    normalized = re.sub(r"[^A-Z0-9]", "", str(value).upper())
    return normalized


def to_decimal(value) -> Decimal:
    return Decimal(str(value))


def money_decimal(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@_ttl_cache(3600, maxsize=2)
def get_usd_rub_cb_today():
    url = "https://www.cbr.ru/scripts/XML_daily.asp"
    r = requests.get(url, timeout=10)
    r.raise_for_status()

    root = ET.fromstring(r.content)
    for valute in root.findall("Valute"):
        char_code = valute.findtext("CharCode")
        if char_code == "USD":
            value_str = valute.findtext("Value", "").replace(",", ".")
            nominal_str = valute.findtext("Nominal", "1")
            usd_rub = Decimal(value_str) / Decimal(nominal_str)
            usd_rub = usd_rub.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            return {
                "date": root.attrib.get("Date"),
                "usd_rub": usd_rub,
            }

    raise RuntimeError("Не удалось получить курс USD/RUB с ЦБ")


def fetch_vm_data(trade_name: str, forts_rows=None):
    trade_name_clean = trade_name.strip()
    trade_name_upper = trade_name_clean.upper()
    trade_name_norm = normalize_trade_key(trade_name_clean)
    if forts_rows is None:
        forts_rows = fetch_forts_securities()
    secid_map = {}
    for row in forts_rows:
        secid, shortname = extract_secid_shortname(row)
        if shortname:
            secid_map[str(shortname).upper()] = secid
    secid = secid_map.get(trade_name_upper)
    if not secid and trade_name_norm:
        normalized_map = {
            normalize_trade_key(shortname): secid_value for shortname, secid_value in secid_map.items()
        }
        secid = normalized_map.get(trade_name_norm)
    if not secid:
        secid_match = [
            extract_secid_shortname(row)[0]
            for row in forts_rows
            if str(extract_secid_shortname(row)[0]).upper() == trade_name_upper
        ]
        if secid_match:
            secid = secid_match[0]
        else:
            partial = [
                extract_secid_shortname(row)[0]
                for row in forts_rows
                if trade_name_upper in str(extract_secid_shortname(row)[1]).upper()
            ]
            if len(partial) == 1:
                secid = partial[0]
            elif len(partial) > 1:
                raise RuntimeError(
                    f"Найдено несколько контрактов для {trade_name_clean}: {', '.join(partial[:5])}"
                )
            elif trade_name_norm:
                normalized_matches = [
                    extract_secid_shortname(row)[0]
                    for row in forts_rows
                    if trade_name_norm in normalize_trade_key(extract_secid_shortname(row)[1])
                ]
                if len(normalized_matches) == 1:
                    secid = normalized_matches[0]
                elif len(normalized_matches) > 1:
                    raise RuntimeError(
                        f"Найдено несколько контрактов для {trade_name_clean}: {', '.join(normalized_matches[:5])}"
                    )
    if not secid:
        raise RuntimeError(f"Контракт {trade_name_clean} не найден в FORTS")

    spec_url = f"https://iss.moex.com/iss/engines/futures/markets/forts/securities/{secid}.json"
    spec_params = {
        "iss.meta": "off",
        "iss.only": "securities,marketdata",
        "securities.columns": "PREVPRICE,MINSTEP,STEPPRICE,LASTDELDATE",        "marketdata.columns": "BID,UPDATETIME,OICHANGE,LASTTOPREVPRICE",
    }
    spec = request_get(spec_url, timeout=2000, params=spec_params).json()

    sec_columns = spec.get("securities", {}).get("columns", [])
    sec_data = spec.get("securities", {}).get("data", [])
    if not sec_data:
        raise RuntimeError("Не удалось получить спецификацию контракта FORTS")
    sec_row = dict(zip(sec_columns, sec_data[0]))

    prev_price_raw = sec_row.get("PREVPRICE")
    minstep_raw = sec_row.get("MINSTEP")
    stepprice_raw = sec_row.get("STEPPRICE")
    last_del_date_raw = sec_row.get("LASTDELDATE")

    market_columns = spec.get("marketdata", {}).get("columns", [])
    market_data = spec.get("marketdata", {}).get("data", [])
    market_row = dict(zip(market_columns, market_data[0])) if market_data else {}
    bid_raw = market_row.get("BID")
    update_time_raw = market_row.get("UPDATETIME")
    oi_change_raw = market_row.get("OICHANGE")
    last_to_prev_price_raw = market_row.get("LASTTOPREVPRICE")

    if prev_price_raw is None or minstep_raw is None or stepprice_raw is None:
        raise RuntimeError("В спецификации FORTS отсутствуют обязательные поля цены")
    if bid_raw is None:
        raise RuntimeError("В marketdata FORTS отсутствует BID — VM по BID рассчитать нельзя")

    prev_price = to_decimal(prev_price_raw)
    minstep = to_decimal(minstep_raw)
    stepprice = to_decimal(stepprice_raw)
    bid_price = to_decimal(bid_raw)

    # Методика VM по заданным пользователем полям:
    # P_today_settle = BID, P_prev_settle = PREVPRICE.
    multiplier = stepprice / minstep
    vm_live = (bid_price - prev_price) * multiplier

    expiration_date = None
    days_to_expiration = None
    if last_del_date_raw:
        try:
            expiration_date = datetime.strptime(str(last_del_date_raw)[:10], "%Y-%m-%d").date()
            days_to_expiration = (expiration_date - datetime.now().date()).days
        except (TypeError, ValueError):
            expiration_date = str(last_del_date_raw)

    trade_date = str(update_time_raw)[:10] if update_time_raw else datetime.now().strftime("%Y-%m-%d")

    return {
        "TRADE_NAME": trade_name_clean,
        "SECID": secid,
        "TRADEDATE": trade_date,
        "PREV_PRICE": float(money_decimal(prev_price)),
        "TODAY_PRICE": float(money_decimal(bid_price)),
        "BID": float(money_decimal(bid_price)),
        "LAST_PRICE": None,
        "QUOTE_TIME": str(update_time_raw) if update_time_raw is not None else None,
        "MULTIPLIER": float(multiplier),
        "VM": float(money_decimal(vm_live)),
        "OICHANGE": int(oi_change_raw) if oi_change_raw is not None else None,
        "LASTTOPREVPRICE": float(Decimal(str(last_to_prev_price_raw))) if last_to_prev_price_raw is not None else None,
        "LASTDELDATE": expiration_date.isoformat() if hasattr(expiration_date, "isoformat") else expiration_date,
        "DAYS_TO_EXPIRATION": days_to_expiration,
    }

# ---------------------------
# Safe CSV/Excel reading helpers
# ---------------------------
def safe_read_csv_string(content: str) -> pd.DataFrame:
    content = content.replace("\r\n", "\n").strip()
    sample = content[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t"])
        sep = dialect.delimiter
    except Exception:
        sep = ","
    try:
        df = pd.read_csv(StringIO(content), sep=sep, dtype=str)
        df.columns = [c.strip().upper() for c in df.columns]
        return df
    except Exception:
        return pd.DataFrame()


def safe_read_filelike(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name
    try:
        if name.lower().endswith(".csv"):
            raw = uploaded_file.getvalue().decode("utf-8-sig")
            return safe_read_csv_string(raw)
        return pd.read_excel(uploaded_file, dtype=str)
    except Exception:
        return pd.DataFrame()


# ---------------------------
# ISIN validation (format + checksum)
# ---------------------------
def isin_format_valid(isin: str) -> bool:
    if not isin or not isinstance(isin, str):
        return False
    return bool(re.match(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$", isin.strip().upper()))

def isin_checksum_valid(isin: str) -> bool:
    """ISIN checksum (Luhn-like). Returns True for valid ISINs."""
    if not isin_format_valid(isin):
        return False
    s = isin.strip().upper()
    converted = ""
    for ch in s[:-1]:
        if ch.isdigit():
            converted += ch
        else:
            converted += str(ord(ch) - 55)
    digits = converted + s[-1]
    arr = [int(x) for x in digits]
    total = 0
    parity = len(arr) % 2
    for i, d in enumerate(arr):
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# ---------------------------
# Load TQOB/TQCB board XML caches (for fallback)
# ---------------------------
@_ttl_cache(3600, maxsize=8)
def fetch_board_xml(board: str):
    url = (
        "https://iss.moex.com/iss/engines/stock/markets/bonds/boards/"
        f"{board.lower()}/securities.xml?marketprice_board=3&iss.meta=off"
    )
    try:
        r = request_get(url, timeout=200)
        xml_content = r.content.decode("utf-8", errors="ignore")
        xml_content = re.sub(r'\sxmlns="[^"]+"', "", xml_content, count=1)
        root = ET.fromstring(xml_content)
        mapping = {}
        for el in root.iter():
            if el.tag.lower().endswith("row"):
                attrs = {k.upper(): v for k, v in el.attrib.items()}
                isin = attrs.get("ISIN", "").strip().upper()
                secid = attrs.get("SECID", "").strip().upper()
                emitterid = attrs.get("EMITTERID", "").strip()
                if isin:
                    mapping[isin] = {"SECID": secid or None, "EMITTERID": emitterid or None, **attrs}
        return mapping
    except Exception:
        return {}


TQOB_MAP: dict = {}
TQCB_MAP: dict = {}
_BOARD_MAPS_LOADED = False

def _get_board_maps():
    global TQOB_MAP, TQCB_MAP, _BOARD_MAPS_LOADED
    if not _BOARD_MAPS_LOADED:
        TQOB_MAP = fetch_board_xml("tqob")
        TQCB_MAP = fetch_board_xml("tqcb")
        _BOARD_MAPS_LOADED = True
    return TQOB_MAP, TQCB_MAP

# ---------------------------
# Fetch emitter & secid (with caching)
# ---------------------------
@_ttl_cache(3600, maxsize=4096)
def fetch_emitter_and_secid(isin: str):
    isin = str(isin).strip().upper()
    if not isin:
        return None, None
    emitter_id = None
    secid = None

    try:
        url = f"https://iss.moex.com/iss/securities/{isin}.json"
        r = request_get(url, timeout=10)
        data = r.json()
        securities = data.get("securities", {})
        cols = securities.get("columns", [])
        rows = securities.get("data", [])
        if rows and cols:
            first = rows[0]
            col_map = {c.upper(): i for i, c in enumerate(cols)}
            if "EMITTER_ID" in col_map:
                emitter_id = first[col_map["EMITTER_ID"]]
            elif "EMITTERID" in col_map:
                emitter_id = first[col_map["EMITTERID"]]
            if "SECID" in col_map:
                secid = first[col_map["SECID"]]
    except Exception:
        pass

    if not secid:
        try:
            url = f"https://iss.moex.com/iss/securities/{isin}.xml?iss.meta=off"
            r = request_get(url, timeout=10)
            xml_content = r.content.decode("utf-8", errors="ignore")
            xml_content = re.sub(r'\sxmlns="[^"]+"', "", xml_content, count=1)
            root = ET.fromstring(xml_content)
            for node in root.iter():
                name_attr = (node.attrib.get("name") or "").upper()
                val_attr = node.attrib.get("value") or ""
                if name_attr == "SECID":
                    secid = val_attr
                elif name_attr in ("EMITTER_ID", "EMITTERID"):
                    emitter_id = val_attr
        except Exception:
            pass

    if not secid:
        tqob_map, tqcb_map = _get_board_maps()
        mapping = tqob_map.get(isin) or tqcb_map.get(isin)
        if mapping:
            secid = mapping.get("SECID")
            if not emitter_id:
                emitter_id = mapping.get("EMITTERID")

    return emitter_id, secid


# ---------------------------
# Core: get bond data per ISIN
# ---------------------------
@_ttl_cache(3600, maxsize=4096)
def get_bond_data(isin: str):
    isin = str(isin).strip().upper()
    try:
        emitter_id, secid = fetch_emitter_and_secid(isin)
        secname = maturity_date = put_date = call_date = None
        record_date = coupon_date = None
        coupon_currency = None
        coupon_value = None
        coupon_value_rub = None
        coupon_value_prc = None

        if secid:
            try:
                url_info = f"https://iss.moex.com/iss/engines/stock/markets/bonds/securities/{secid}.json"
                r = request_get(url_info, timeout=10)
                data_info = r.json()
                rows_info = data_info.get("securities", {}).get("data", [])
                cols_info = data_info.get("securities", {}).get("columns", [])
                if rows_info and cols_info:
                    info = dict(zip([c.upper() for c in cols_info], rows_info[0]))
                    secname = info.get("SECNAME") or info.get("SEC_NAME") or secname
                    maturity_date = info.get("MATDATE") or maturity_date
                    put_date = info.get("PUTOPTIONDATE") or put_date
                    call_date = info.get("CALLOPTIONDATE") or call_date
            except Exception:
                pass

        if not secname or not maturity_date:
            try:
                url_info_isin = f"https://iss.moex.com/iss/securities/{isin}.json"
                r = request_get(url_info_isin, timeout=10)
                data_info_isin = r.json()
                rows = data_info_isin.get("securities", {}).get("data", [])
                cols = data_info_isin.get("securities", {}).get("columns", [])
                if rows and cols:
                    info = dict(zip([c.upper() for c in cols], rows[0]))
                    secname = secname or info.get("SECNAME") or info.get("SEC_NAME")
                    maturity_date = maturity_date or info.get("MATDATE") or info.get("MATDATE")
                    put_date = put_date or info.get("PUTOPTIONDATE") or info.get("PUT_OPTION_DATE")
                    call_date = call_date or info.get("CALLOPTIONDATE") or info.get("CALL_OPTION_DATE")
            except Exception:
                pass

        coupons_data = None
        columns_coupons = []
        bondization_faceunit = None

        def try_fetch_bondization(identifier: str):
            try:
                url_coupons = (
                    "https://iss.moex.com/iss/statistics/engines/stock/markets/bonds/"
                    f"bondization/{identifier}.json?iss.only=coupons,bondization&iss.meta=off"
                )
                r = request_get(url_coupons, timeout=10)
                data = r.json()
                coupons = data.get("coupons", {}).get("data", [])
                cols = data.get("coupons", {}).get("columns", [])
                bond_rows = data.get("bondization", {}).get("data", [])
                bond_cols = data.get("bondization", {}).get("columns", [])
                faceunit = None
                if bond_rows and bond_cols:
                    bond_info = dict(zip([c.upper() for c in bond_cols], bond_rows[0]))
                    faceunit = bond_info.get("FACEUNIT") or bond_info.get("FACEUNIT_S")
                return coupons, cols, faceunit
            except Exception:
                return None, [], None

        if secid:
            coupons_data, columns_coupons, bondization_faceunit = try_fetch_bondization(secid)

        if isin and (not coupons_data or not columns_coupons):
            coupons_data_fallback, columns_coupons_fallback, bondization_faceunit_fallback = try_fetch_bondization(isin)
            if coupons_data_fallback and columns_coupons_fallback:
                coupons_data = coupons_data_fallback
                columns_coupons = columns_coupons_fallback
            if not bondization_faceunit:
                bondization_faceunit = bondization_faceunit_fallback or bondization_faceunit

        if coupons_data and columns_coupons:
            df_coupons = pd.DataFrame(coupons_data, columns=columns_coupons)
            cols_upper = [c.upper() for c in df_coupons.columns]
            df_coupons.columns = cols_upper
            today = pd.to_datetime(datetime.today().date())
            possible_coupon_date_cols = [c for c in cols_upper if "COUPON" in c and "DATE" in c]
            possible_record_date_cols = [c for c in cols_upper if "RECORD" in c and "DATE" in c]

            def next_future_date(series):
                try:
                    s = pd.to_datetime(series, errors="coerce")
                    s = s[s >= today]
                    if not s.empty:
                        return s.min().strftime("%Y-%m-%d")
                except Exception:
                    pass
                return None

            coupon_found = None
            for col in possible_coupon_date_cols:
                candidate = next_future_date(df_coupons[col])
                if candidate:
                    coupon_found = candidate
                    break
            if not coupon_found:
                all_dates = []
                for col in df_coupons.columns:
                    try:
                        s = pd.to_datetime(df_coupons[col], errors="coerce")
                        s = s[s >= today]
                        if not s.empty:
                            all_dates.append(s.min())
                    except Exception:
                        pass
                if all_dates:
                    coupon_found = min(all_dates).strftime("%Y-%m-%d")
            coupon_date = coupon_found

            record_found = None
            for col in possible_record_date_cols:
                candidate = next_future_date(df_coupons[col])
                if candidate:
                    record_found = candidate
                    break
            record_date = record_found

            if bondization_faceunit:
                coupon_currency = bondization_faceunit
            else:
                faceunit_cols = [c for c in df_coupons.columns if "FACEUNIT" in c or c == "FACEUNIT_S"]
                if faceunit_cols:
                    for c in faceunit_cols:
                        vals = df_coupons[c].dropna().astype(str)
                        if not vals.empty and vals.iloc[0].strip():
                            coupon_currency = vals.iloc[0].strip()
                            break

            val_col = None
            val_rub_col = None
            val_prc_col = None
            for c in df_coupons.columns:
                uc = c.upper()
                if uc in ("VALUE", "VALUE_COUPON", "COUPONVALUE") and not val_col:
                    val_col = c
                if "VALUE_RUB" in uc and not val_rub_col:
                    val_rub_col = c
                if uc in ("VALUEPRC", "VALUE_PRC", "VALUE%") and not val_prc_col:
                    val_prc_col = c
            if not val_col:
                for c in df_coupons.columns:
                    if re.match(r"^VALUE$", c, flags=re.IGNORECASE):
                        val_col = c
                        break
            if not val_rub_col:
                for c in df_coupons.columns:
                    if re.search(r"RUB", c, flags=re.IGNORECASE):
                        if "VALUE" in c.upper() or "RUB" in c.upper():
                            val_rub_col = c
                            break
            if not val_prc_col:
                for c in df_coupons.columns:
                    if re.search(r"PRC|PERC|%|PERCENT", c, flags=re.IGNORECASE):
                        val_prc_col = c
                        break

            chosen_row = None
            if coupon_date:
                for c in possible_coupon_date_cols:
                    try:
                        mask = pd.to_datetime(df_coupons[c], errors="coerce").dt.strftime("%Y-%m-%d") == coupon_date
                        rows = df_coupons[mask]
                        if not rows.empty:
                            chosen_row = rows.iloc[0]
                            break
                    except Exception:
                        pass
            if chosen_row is None:
                for idx in range(len(df_coupons)):
                    row = df_coupons.iloc[idx]
                    has_val = False
                    for colcheck in (val_col, val_rub_col, val_prc_col):
                        try:
                            if colcheck and pd.notnull(row.get(colcheck)):
                                has_val = True
                                break
                        except Exception:
                            pass
                    if has_val:
                        chosen_row = row
                        break

            def norm_str(v):
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return None
                try:
                    return str(v)
                except Exception:
                    return None

            if chosen_row is not None:
                coupon_value = norm_str(chosen_row.get(val_col)) if val_col else None
                coupon_value_rub = norm_str(chosen_row.get(val_rub_col)) if val_rub_col else None
                coupon_value_prc = norm_str(chosen_row.get(val_prc_col)) if val_prc_col else None

        if not record_date or not coupon_date or not coupon_currency:
            tqob_map, tqcb_map = _get_board_maps()
            mapping = tqob_map.get(isin) or tqcb_map.get(isin)
            if mapping:
                if not record_date:
                    record_date = mapping.get("RECORDDATE") or mapping.get("RECORD_DATE") or mapping.get("RECORD")
                if not coupon_date:
                    coupon_date = mapping.get("COUPONDATE") or mapping.get("COUPON_DATE") or mapping.get("COUPON")
                if not coupon_currency:
                    coupon_currency = mapping.get("FACEUNIT") or mapping.get("FACEUNIT_S") or mapping.get("FACEUNIT")

        def fmt(date):
            if pd.isna(date) or not date:
                return None
            try:
                return pd.to_datetime(date).strftime("%Y-%m-%d")
            except Exception:
                return None

        return {
            "ISIN": isin,
            "Код эмитента": emitter_id or "",
            "Наименование инструмента": secname or "",
            "Дата погашения": fmt(maturity_date),
            "Дата оферты Put": fmt(put_date),
            "Дата оферты Call": fmt(call_date),
            "Дата фиксации купона": fmt(record_date),
            "Дата купона": fmt(coupon_date),
            "Валюта купона": coupon_currency or "",
            "Купон в валюте": coupon_value or "",
            "Купон в Руб": coupon_value_rub or "",
            "Купон %": coupon_value_prc or "",
        }
    except Exception:
        return {
            "ISIN": isin,
            "Код эмитента": "",
            "Наименование инструмента": "",
            "Дата погашения": None,
            "Дата оферты Put": None,
            "Дата оферты Call": None,
            "Дата фиксации купона": None,
            "Дата купона": None,
            "Валюта купона": "",
            "Купон в валюте": "",
            "Купон в Руб": "",
            "Купон %": "",
        }


# ---------------------------
# Calendar helpers
# ---------------------------
@_ttl_cache(3600, maxsize=4096)
def get_bond_schedule(isin: str):
    isin = str(isin).strip().upper()
    emitter_id, secid = fetch_emitter_and_secid(isin)
    maturity_date = put_date = call_date = None
    coupon_events = {}
    facevalue = None

    if secid:
        try:
            url_info = f"https://iss.moex.com/iss/engines/stock/markets/bonds/securities/{secid}.json"
            r = request_get(url_info, timeout=10)
            data_info = r.json()
            rows_info = data_info.get("securities", {}).get("data", [])
            cols_info = data_info.get("securities", {}).get("columns", [])
            if rows_info and cols_info:
                info = dict(zip([c.upper() for c in cols_info], rows_info[0]))
                maturity_date = info.get("MATDATE") or maturity_date
                put_date = info.get("PUTOPTIONDATE") or put_date
                call_date = info.get("CALLOPTIONDATE") or call_date
                if facevalue is None:
                    facevalue = parse_number(info.get("FACEVALUE") or info.get("FACEVALUE_RUB"))
        except Exception:
            pass

    if not maturity_date:
        try:
            url_info_isin = f"https://iss.moex.com/iss/securities/{isin}.json"
            r = request_get(url_info_isin, timeout=10)
            data_info_isin = r.json()
            rows = data_info_isin.get("securities", {}).get("data", [])
            cols = data_info_isin.get("securities", {}).get("columns", [])
            if rows and cols:
                info = dict(zip([c.upper() for c in cols], rows[0]))
                maturity_date = maturity_date or info.get("MATDATE")
                put_date = put_date or info.get("PUTOPTIONDATE") or info.get("PUT_OPTION_DATE")
                call_date = call_date or info.get("CALLOPTIONDATE") or info.get("CALL_OPTION_DATE")
                if facevalue is None:
                    facevalue = parse_number(info.get("FACEVALUE") or info.get("FACEVALUE_RUB"))
        except Exception:
            pass

    def try_fetch_bondization(identifier: str):
        try:
            url_coupons = (
                "https://iss.moex.com/iss/statistics/engines/stock/markets/bonds/"
                f"bondization/{identifier}.json?iss.only=coupons,bondization&iss.meta=off"
            )
            r = request_get(url_coupons, timeout=10)
            data = r.json()
            coupons = data.get("coupons", {}).get("data", [])
            cols = data.get("coupons", {}).get("columns", [])
            bond_rows = data.get("bondization", {}).get("data", [])
            bond_cols = data.get("bondization", {}).get("columns", [])
            bond_info = None
            if bond_rows and bond_cols:
                bond_info = dict(zip([c.upper() for c in bond_cols], bond_rows[0]))
            return coupons, cols, bond_info
        except Exception:
            return None, [], None

    coupons_data = columns_coupons = None
    bond_info = None
    if secid:
        coupons_data, columns_coupons, bond_info = try_fetch_bondization(secid)

    if isin and (not coupons_data or not columns_coupons):
        coupons_data_fallback, columns_coupons_fallback, bond_info_fallback = try_fetch_bondization(isin)
        if coupons_data_fallback and columns_coupons_fallback:
            coupons_data = coupons_data_fallback
            columns_coupons = columns_coupons_fallback
        if not bond_info:
            bond_info = bond_info_fallback or bond_info

    if bond_info:
        for key, value in bond_info.items():
            if key.startswith("FACEVALUE") and value not in (None, "", "None"):
                facevalue = parse_number(value)
                if facevalue is not None:
                    break

    if coupons_data and columns_coupons:
        df_coupons = pd.DataFrame(coupons_data, columns=columns_coupons)
        df_coupons.columns = [c.upper() for c in df_coupons.columns]
        date_cols = [c for c in df_coupons.columns if "COUPON" in c and "DATE" in c]
        if not date_cols:
            date_cols = [c for c in df_coupons.columns if c.endswith("DATE")]

        val_rub_col = next((c for c in df_coupons.columns if "VALUE_RUB" in c), None)
        val_col = next(
            (c for c in df_coupons.columns if c in ("VALUE", "VALUE_COUPON", "COUPONVALUE")),
            None,
        )
        for _, row in df_coupons.iterrows():
            coupon_date = None
            for col in date_cols:
                dt = pd.to_datetime(row.get(col), errors="coerce")
                if pd.notna(dt):
                    coupon_date = dt.strftime("%Y-%m-%d")
                    break
            if not coupon_date:
                continue
            raw_value = row.get(val_rub_col) if val_rub_col else row.get(val_col)
            coupon_value = parse_number(raw_value)
            coupon_events[coupon_date] = coupon_value

    def fmt(date):
        if pd.isna(date) or not date:
            return None
        try:
            return pd.to_datetime(date).strftime("%Y-%m-%d")
        except Exception:
            return None

    return {
        "ISIN": isin,
        "Код эмитента": emitter_id or "",
        "Дата погашения": fmt(maturity_date),
        "Дата оферты Put": fmt(put_date),
        "Дата оферты Call": fmt(call_date),
        "Купоны": coupon_events,
        "Номинал": facevalue,
    }


# ---------------------------
# Sequential fetch with safe progress updates
# ---------------------------
def fetch_isins(isins, show_progress=False):
    results = []
    for isin in isins:
        try:
            results.append(get_bond_data(isin))
        except Exception:
            results.append({
                "ISIN": isin, "Код эмитента": "", "Наименование инструмента": "",
                "Дата погашения": None, "Дата оферты Put": None, "Дата оферты Call": None,
                "Дата фиксации купона": None, "Дата купона": None, "Валюта купона": "",
                "Купон в валюте": "", "Купон в Руб": "", "Купон %": "",
            })
    return results

# ---------------------------
# Portfolio valuation helpers
# ---------------------------
def parse_portfolio_entries(raw_text: str) -> tuple[list[dict], list[str]]:
    """Parse lines like `ISIN | Amount` into normalized portfolio entries."""
    entries: list[dict] = []
    invalid_rows: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in re.split(r"[,;|/\t]+", line) if part.strip()]
        if len(parts) < 2:
            invalid_rows.append(line)
            continue
        isin = parts[0].upper()
        amount = parse_number(parts[1])
        if not isin_format_valid(isin) or not isin_checksum_valid(isin) or amount is None or amount <= 0:
            invalid_rows.append(line)
            continue
        entries.append({"ISIN": isin, "Количество": amount})
    return entries, invalid_rows


def _first_present_number(row: dict, columns: tuple[str, ...]) -> float | None:
    normalized = {str(key).upper(): value for key, value in (row or {}).items()}
    for column in columns:
        value = parse_number(normalized.get(column.upper()))
        if value is not None:
            return value
    return None


def _first_present_text(row: dict, columns: tuple[str, ...]) -> str:
    normalized = {str(key).upper(): value for key, value in (row or {}).items()}
    for column in columns:
        value = normalized.get(column.upper())
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        text = str(value).strip()
        if text and text.lower() != "nan":
            return text
    return ""


def _parse_portfolio_date(value):
    if value is None or pd.isna(value):
        return None
    try:
        parsed = pd.to_datetime(value, errors="coerce")
    except Exception:
        return None
    if pd.isna(parsed):
        return None
    try:
        return parsed.date()
    except Exception:
        return None


def _format_portfolio_date(value) -> str:
    parsed_date = _parse_portfolio_date(value)
    return parsed_date.strftime("%Y-%m-%d") if parsed_date else ""


def _portfolio_emitent_name(row: dict) -> str:
    return _first_present_text(
        row,
        (
            "EMITENTNAME",
            "EMITENT_NAME",
            "EMITENT_TITLE",
            "EMITENTTITLE",
            "ISSUERNAME",
            "ISSUER",
        ),
    )


def _portfolio_emitent_id(row: dict) -> str:
    return _first_present_text(row, ("EMITTER_ID", "EMITTERID", "EMITENT_ID", "EMITENTID"))


@_ttl_cache(3600, maxsize=2)
def fetch_portfolio_p_issuer_map() -> dict[str, str]:
    csv_path = Path(__file__).resolve().parent.parent / "Pifagr_name_with_emitter.csv"
    try:
        df_emitters = pd.read_csv(csv_path, dtype=str)
    except Exception:
        try:
            df_emitters = pd.read_csv(
                "https://raw.githubusercontent.com/mainarkler/Bond_date/refs/heads/main/Pifagr_name_with_emitter.csv",
                dtype=str,
            )
        except Exception:
            return {}

    normalized_columns = {str(column).strip().lower(): column for column in df_emitters.columns}
    issuer_column = normalized_columns.get("issuer")
    emitter_id_column = normalized_columns.get("emitent_id") or normalized_columns.get("emitter_id")
    if not issuer_column or not emitter_id_column:
        return {}

    mapping_df = df_emitters[[emitter_id_column, issuer_column]].dropna(subset=[emitter_id_column]).copy()
    mapping_df[emitter_id_column] = mapping_df[emitter_id_column].astype(str).str.strip()
    mapping_df[issuer_column] = mapping_df[issuer_column].fillna("").astype(str).str.strip()
    return dict(zip(mapping_df[emitter_id_column], mapping_df[issuer_column]))


def portfolio_p_issuer_by_emitent_id(emitent_id: str, p_issuer_map: dict[str, str]) -> str:
    normalized = str(emitent_id or "").strip()
    if not normalized:
        return ""
    return p_issuer_map.get(normalized, "")


def _portfolio_bond_nominal_currency(row: dict) -> str:
    return _first_present_text(row, ("FACEUNIT", "FACEUNIT_S", "FACEUNIT_NAME"))


def _normalize_portfolio_currency(currency: str) -> str:
    normalized = str(currency or "").strip().upper()
    currency_aliases = {
        "": "",
        "—": "",
        "-": "",
        "RUR": "RUB",
        "SUR": "RUB",
        "RUB": "RUB",
        "РУБ": "RUB",
        "РУБ.": "RUB",
        "РОССИЙСКИЙ РУБЛЬ": "RUB",
    }
    return currency_aliases.get(normalized, normalized)


@_ttl_cache(3600, maxsize=2)
def fetch_cbr_currency_rates() -> dict[str, float]:
    rates = {"RUB": 1.0, "RUR": 1.0, "SUR": 1.0}
    response = request_get("https://www.cbr.ru/scripts/XML_daily.asp", timeout=30)
    xml_content = response.content.decode("windows-1251", errors="ignore")
    root = ET.fromstring(xml_content)
    for valute in root.findall("Valute"):
        char_code = (valute.findtext("CharCode") or "").strip().upper()
        nominal = parse_number(valute.findtext("Nominal")) or 1.0
        value = parse_number(valute.findtext("Value"))
        if char_code and value is not None and nominal:
            rates[char_code] = value / nominal
    return rates


def portfolio_currency_rate_to_rub(currency: str, rates: dict[str, float]) -> float | None:
    normalized = _normalize_portfolio_currency(currency)
    if not normalized:
        return None
    return rates.get(normalized)


def _portfolio_is_fund_like(row: dict) -> bool:
    group = str(row.get("GROUP", "")).lower()
    type_value = str(row.get("TYPE", "")).lower()
    text = f"{group} {type_value}"
    return any(token in text for token in ("pif", "ppif", "etf", "mutual", "fund", "пиф"))


def _portfolio_instrument_type(row: dict, market: str) -> str:
    group = str(row.get("GROUP", "")).lower()
    type_value = str(row.get("TYPE", "")).lower()
    if "bond" in group or "bond" in type_value or market == "bonds":
        return "Облигация"
    if _portfolio_is_fund_like(row):
        return "ПИФ"
    if market == "shares":
        return "Акция"
    return "Инструмент"


def _portfolio_rows_to_dicts(payload: dict, block_name: str) -> list[dict]:
    block = payload.get(block_name, {}) if isinstance(payload, dict) else {}
    rows = block.get("data", []) or []
    columns = [str(column).upper() for column in block.get("columns", []) or []]
    return [dict(zip(columns, row)) for row in rows]


@_ttl_cache(900, maxsize=4096)
def fetch_portfolio_security_boards(secid: str) -> list[dict]:
    secid = str(secid).strip().upper()
    if not secid:
        return []
    try:
        payload = request_json(
            f"https://iss.moex.com/iss/securities/{secid}/boards.json",
            params={"iss.meta": "off", "iss.only": "boards"},
            timeout=30,
        )
        return _portfolio_rows_to_dicts(payload, "boards")
    except Exception:
        return []


def _portfolio_candidate_markets(row: dict, boards: list[dict]) -> set[str]:
    markets = {str(board.get("MARKET", "")).strip().lower() for board in boards if board.get("MARKET")}
    group = str(row.get("GROUP", "")).lower()
    type_value = str(row.get("TYPE", "")).lower()
    if "bond" in group or "bond" in type_value:
        markets.add("bonds")
    if any(token in group or token in type_value for token in ("share", "stock", "common_share", "preferred_share")):
        markets.add("shares")
    return markets


def _portfolio_primary_board(boards: list[dict], market: str) -> str:
    market = str(market).lower()
    market_boards = [board for board in boards if str(board.get("MARKET", "")).lower() == market]
    traded_boards = [board for board in market_boards if str(board.get("IS_TRADED", "")).strip() in {"1", "1.0", "True", "true"}]
    candidates = traded_boards or market_boards

    preferred_order = ("TQBR", "TQTF", "TQIF", "TQOB", "TQCB", "TQOD", "TQIR", "EQBR")
    for preferred in preferred_order:
        for board in candidates:
            if str(board.get("BOARDID", "")).upper() == preferred:
                return preferred

    primary = [board for board in candidates if str(board.get("IS_PRIMARY", "")).strip() in {"1", "1.0", "True", "true"}]
    if primary:
        return str(primary[0].get("BOARDID", "")).strip().upper()
    if candidates:
        return str(candidates[0].get("BOARDID", "")).strip().upper()
    return ""


def _portfolio_candidate_rank(row: dict, requested_isin: str) -> tuple[int, int, str]:
    group = str(row.get("GROUP", "")).lower()
    type_value = str(row.get("TYPE", "")).lower()
    is_exact_isin = str(row.get("ISIN", "")).strip().upper() == requested_isin
    is_bond = "bond" in group or "bond" in type_value
    is_stock_share = any(token in group or token in type_value for token in ("stock_shares", "common_share", "preferred_share"))
    is_share_like = any(token in group or token in type_value for token in ("share", "stock"))
    is_fund_like = _portfolio_is_fund_like(row)

    if is_bond:
        instrument_rank = 0
    elif is_stock_share:
        instrument_rank = 1
    elif is_share_like and not is_fund_like:
        instrument_rank = 2
    elif is_fund_like:
        instrument_rank = 4
    else:
        instrument_rank = 3
    return (0 if is_exact_isin else 1, instrument_rank, str(row.get("SECID", "")))


@_ttl_cache(900, maxsize=4096)
def resolve_portfolio_instrument(isin: str) -> dict:
    isin = str(isin).strip().upper()
    raw_candidates: list[dict] = []

    for url, params in (
        (
            f"https://iss.moex.com/iss/securities/{isin}.json",
            {"iss.meta": "off", "iss.only": "securities"},
        ),
        (
            "https://iss.moex.com/iss/securities.json",
            {"q": isin, "iss.meta": "off", "iss.only": "securities"},
        ),
    ):
        try:
            payload = request_json(url, params=params, timeout=30)
            raw_candidates.extend(_portfolio_rows_to_dicts(payload, "securities"))
        except Exception:
            continue

    by_key: dict[tuple[str, str], dict] = {}
    for row in raw_candidates:
        row = {str(key).upper(): value for key, value in row.items()}
        row_isin = str(row.get("ISIN", "")).strip().upper()
        secid = str(row.get("SECID", "")).strip().upper()
        if row_isin != isin or not secid:
            continue
        row["ISIN"] = row_isin
        row["SECID"] = secid
        by_key[(row_isin, secid)] = row

    candidates = list(by_key.values())
    if not candidates:
        raise ValueError(f"ISIN {isin} не найден на MOEX")

    enriched_candidates = []
    for row in sorted(candidates, key=lambda candidate: _portfolio_candidate_rank(candidate, isin)):
        boards = fetch_portfolio_security_boards(str(row.get("SECID", "")))
        markets = _portfolio_candidate_markets(row, boards)
        if "bonds" in markets:
            market = "bonds"
        elif "shares" in markets:
            market = "shares"
        else:
            market = ""
        instrument_type = _portfolio_instrument_type(row, market)
        enriched_candidates.append({"row": row, "boards": boards, "market": market, "type": instrument_type})

    chosen = next((item for item in enriched_candidates if item["market"] in {"shares", "bonds"}), enriched_candidates[0])
    row = chosen["row"]
    market = chosen["market"]
    instrument_type = chosen["type"]
    if market not in {"shares", "bonds"}:
        raise ValueError(f"Для ISIN {isin} MOEX не вернул рынок акций или облигаций")

    return {
        "ISIN": isin,
        "SECID": str(row.get("SECID", "")).strip().upper(),
        "Название": _first_present_text(row, ("SHORTNAME", "SECNAME", "NAME")),
        "Эмитент": _portfolio_emitent_name(row),
        "emitent_ID": _portfolio_emitent_id(row),
        "Тип": instrument_type,
        "Рынок": market,
        "Основной режим": _portfolio_primary_board(chosen["boards"], market),
        "Группа": str(row.get("GROUP", "")).strip(),
    }


def _portfolio_security_payloads(secid: str, market: str, board: str = "") -> list[dict]:
    urls = []
    if board:
        urls.append(
            f"https://iss.moex.com/iss/engines/stock/markets/{market}/boards/{board}/securities/{secid}.json"
        )
    urls.append(f"https://iss.moex.com/iss/engines/stock/markets/{market}/securities/{secid}.json")

    payloads = []
    seen_urls = set()
    for url in urls:
        if url in seen_urls:
            continue
        seen_urls.add(url)
        try:
            payloads.append(request_json(url, timeout=30, params={"iss.meta": "off"}))
        except Exception:
            continue
    return payloads


@_ttl_cache(300, maxsize=4096)
def fetch_portfolio_market_snapshot(isin: str) -> dict:
    profile = resolve_portfolio_instrument(isin)
    secid = profile.get("SECID")
    market = profile.get("Рынок")
    board = profile.get("Основной режим", "")
    if not secid or market not in {"shares", "bonds"}:
        raise ValueError(f"Не удалось определить рынок для {isin}")

    security_row: dict = {}
    market_row: dict = {}
    price = None
    price_columns = (
        "MARKETPRICE",
        "LAST",
        "LCURRENTPRICE",
        "LEGALCLOSEPRICE",
        "CLOSEPRICE",
        "WAPRICE",
        "PREVPRICE",
        "PREVWAPRICE",
        "PREVLEGALCLOSEPRICE",
    )

    for payload in _portfolio_security_payloads(secid, market, board):
        securities = _portfolio_rows_to_dicts(payload, "securities")
        marketdata = _portfolio_rows_to_dicts(payload, "marketdata")
        if securities and not security_row:
            security_row = securities[0]
        for row in marketdata:
            candidate_price = _first_present_number(row, price_columns)
            if candidate_price is not None and candidate_price > 0:
                market_row = row
                price = candidate_price
                break
        if price is not None:
            break

    if price is None:
        price = _first_present_number(security_row, price_columns)

    combined_row = {**security_row, **market_row}
    name = _first_present_text(security_row, ("SECNAME", "SHORTNAME", "NAME")) or profile.get("Название", "")
    emitter_name = _portfolio_emitent_name(combined_row) or profile.get("Эмитент", "")
    emitter_id = _portfolio_emitent_id(combined_row) or profile.get("emitent_ID", "")
    bond_subtype = ""
    if market == "bonds":
        bond_subtype = _first_present_text(combined_row, ("SECSUBTYPE", "SEC_SUBTYPE"))
        facevalue = _first_present_number(
            security_row,
            ("FACEVALUE", "INITIALFACEVALUE", "LOTVALUE", "FACEVALUE_RUB"),
        )
        accrued_interest = _first_present_number(combined_row, ("ACCRUEDINT", "ACCRUEDINTEREST")) or 0.0
        currency = _portfolio_bond_nominal_currency(security_row) or _portfolio_bond_nominal_currency(market_row)
        if not currency:
            currency = _first_present_text(
                combined_row,
                ("CURRENCYID", "CURRENCY", "SETTLECURRENCY", "PRICECURRENCY"),
            )
        unit_value = None
        if price is not None and facevalue is not None:
            unit_value = facevalue * price / 100 + accrued_interest
    else:
        facevalue = None
        accrued_interest = None
        currency = _first_present_text(
            combined_row,
            ("CURRENCYID", "CURRENCY", "SETTLECURRENCY", "PRICECURRENCY"),
        )
        unit_value = price

    if unit_value is None:
        raise ValueError(f"Для ISIN {isin} не удалось получить цену инструмента")

    return {
        **profile,
        "Название": name,
        "Эмитент": emitter_name,
        "emitent_ID": emitter_id,
        "Тип облигации": bond_subtype,
        "Валюта инструмента": _normalize_portfolio_currency(currency) or "—",
        "Цена": price,
        "Номинал": facevalue,
        "НКД": accrued_interest,
        "Стоимость одной бумаги": unit_value,
    }


def calculate_bond_portfolio_duration(put_date: str, maturity_date: str) -> tuple[str, int | None, float | None]:
    today = datetime.today().date()
    future_events = []
    for event_name, value in (("Put оферта", put_date), ("Погашение", maturity_date)):
        event_date = _parse_portfolio_date(value)
        if event_date and event_date >= today:
            future_events.append((event_date, event_name))
    if not future_events:
        return "", None, None
    event_date, event_name = min(future_events, key=lambda item: item[0])
    days = (event_date - today).days
    return event_name, days, days / 360


def build_portfolio_composition(
    df: pd.DataFrame,
    group_column: str,    value_column: str = "Стоимость инструмента, RUB",
    total_value: float | None = None,
) -> pd.DataFrame:
    if df.empty or group_column not in df.columns or value_column not in df.columns:
        return pd.DataFrame(columns=[group_column, "Стоимость, RUB", "Доля портфеля, %"])
    total_value = float(total_value or pd.to_numeric(df[value_column], errors="coerce").sum())
    result = (
        df.assign(**{value_column: pd.to_numeric(df[value_column], errors="coerce").fillna(0.0)})
        .groupby(group_column, dropna=False, as_index=False)[value_column]
        .sum()
        .rename(columns={value_column: "Стоимость, RUB"})
        .sort_values("Стоимость, RUB", ascending=False)
    )
    result[group_column] = result[group_column].fillna("—").replace("", "—")
    result["Доля портфеля, %"] = np.where(
        total_value > 0,
        result["Стоимость, RUB"] / total_value * 100,
        0.0,
    )
    return result


def build_portfolio_report(entries: list[dict]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], list[str]]:
    rows = []
    errors = []
    try:
        rates = fetch_cbr_currency_rates()
    except Exception as exc:
        rates = {"RUB": 1.0, "RUR": 1.0, "SUR": 1.0}
        errors.append(f"CBR: не удалось загрузить курсы валют ({exc})")
    p_issuer_map = fetch_portfolio_p_issuer_map()

    for entry in entries:
        isin = entry["ISIN"]
        quantity = entry["Количество"]
        try:
            snapshot = fetch_portfolio_market_snapshot(isin)
            instrument_value = None
            unit_value = snapshot.get("Стоимость одной бумаги")
            if unit_value is not None:
                instrument_value = unit_value * quantity

            currency = _normalize_portfolio_currency(snapshot.get("Валюта инструмента", "")) or "—"
            rate_to_rub = portfolio_currency_rate_to_rub(currency, rates)
            instrument_value_rub = None
            if instrument_value is not None and rate_to_rub is not None:
                instrument_value_rub = instrument_value * rate_to_rub

            row = {
                "ISIN": isin,
                "SECID": snapshot.get("SECID", ""),
                "Тип": snapshot.get("Тип", ""),
                "Тип облигации": snapshot.get("Тип облигации", ""),
                "Название": snapshot.get("Название", ""),
                "Эмитент": snapshot.get("Эмитент", ""),
                "emitent_ID": snapshot.get("emitent_ID", ""),
                "P_issuer": portfolio_p_issuer_by_emitent_id(snapshot.get("emitent_ID", ""), p_issuer_map),
                "Количество": quantity,
                "Валюта инструмента": currency,
                "Курс к RUB": rate_to_rub,
                "Цена": snapshot.get("Цена"),
                "Номинал": snapshot.get("Номинал"),
                "НКД, RUB": snapshot.get("НКД"),
                "Стоимость одной бумаги": unit_value,
                "Стоимость инструмента": instrument_value,
                "Стоимость инструмента, RUB": instrument_value_rub,
                "Доля портфеля, %": None,
                "Дата оферты Put": "",
                "Дата погашения": "",
                "Событие для дюрации": "",
                "Дюрация (дни/360)": None,
                "Валюта купона": "",
                "Размер купона": "",
            }

            if snapshot.get("Рынок") == "bonds":
                bond_data = get_bond_data(isin)
                put_date = _format_portfolio_date(bond_data.get("Дата оферты Put"))
                maturity_date = _format_portfolio_date(bond_data.get("Дата погашения"))
                duration_event, duration_days, duration_years = calculate_bond_portfolio_duration(
                    put_date,
                    maturity_date,
                )
                row.update(
                    {
                        "Дата оферты Put": put_date,
                        "Дата погашения": maturity_date,
                        "Событие для дюрации": duration_event,
                        "Дюрация (дни/360)": round(duration_years, 2) if duration_years is not None else None,
                        "Валюта купона": bond_data.get("Валюта купона", ""),
                        "Размер купона": bond_data.get("Купон в валюте", ""),
                    }
                )
            rows.append(row)
        except Exception as exc:
            errors.append(f"{isin}: {exc}")

    df = pd.DataFrame(rows)
    if df.empty or "Стоимость инструмента, RUB" not in df.columns:
        total_value_rub = 0.0
    else:
        df["Стоимость инструмента, RUB"] = pd.to_numeric(df["Стоимость инструмента, RUB"], errors="coerce")
        total_value_rub = float(df["Стоимость инструмента, RUB"].fillna(0.0).sum())
        df["Доля портфеля, %"] = np.where(
            total_value_rub > 0,
            df["Стоимость инструмента, RUB"].fillna(0.0) / total_value_rub * 100,
            0.0,
        )

    totals = pd.DataFrame([{"Общая стоимость портфеля, RUB": total_value_rub}])
    reports = {
        "totals": totals,
        "currency_composition": build_portfolio_composition(df, "Валюта инструмента", total_value=total_value_rub),
        "type_composition": build_portfolio_composition(df, "Тип", total_value=total_value_rub),
        "emitter_composition": build_portfolio_composition(df, "Эмитент", total_value=total_value_rub),
    }
    return df, reports, errors


def _portfolio_excel_is_percent_column(column_name: str) -> bool:
    return "%" in str(column_name)


def _portfolio_excel_is_money_column(column_name: str) -> bool:
    normalized = str(column_name).lower()
    if "цена" in normalized:
        return False
    money_markers = ("стоимость", "rub", "номинал", "нкд", "купон")
    return any(marker in normalized for marker in money_markers)


def _prepare_portfolio_excel_section(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()
    for column in prepared.columns:
        if _portfolio_excel_is_percent_column(column):
            converted = pd.to_numeric(prepared[column], errors="coerce")
            if converted.notna().any():
                prepared[column] = converted.round(2)
        elif _portfolio_excel_is_money_column(column):
            converted = pd.to_numeric(prepared[column], errors="coerce")
            if converted.notna().any():
                prepared[column] = converted.round(0)
    return prepared


def _format_portfolio_excel_section(worksheet, section_df: pd.DataFrame, header_row: int) -> None:
    money_format = '#,##0'
    percent_format = '0.00'
    data_start_row = header_row + 1
    data_end_row = header_row + len(section_df)
    if data_end_row < data_start_row:
        return
    for col_idx, column_name in enumerate(section_df.columns, start=1):
        if _portfolio_excel_is_percent_column(column_name):
            number_format = percent_format
        elif _portfolio_excel_is_money_column(column_name):
            number_format = money_format
        else:
            continue
        for row_idx in range(data_start_row, data_end_row + 1):
            worksheet.cell(row=row_idx, column=col_idx).number_format = number_format


def build_portfolio_limit_request_df(details_df: pd.DataFrame) -> pd.DataFrame:
    limit_columns = {
        "Эмитент": "эмитент",
        "emitent_ID": "emitent_ID",
        "P_issuer": "P_issuer",
        "ISIN": "isin",
        "Стоимость инструмента, RUB": "стоимость в рублях",
        "Тип": "тип",
    }
    if details_df.empty:
        return pd.DataFrame(columns=list(limit_columns.values()))
    limit_df = details_df.reindex(columns=limit_columns.keys()).rename(columns=limit_columns)
    limit_df["эмитент"] = limit_df["эмитент"].fillna("—").replace("", "—")
    limit_df["emitent_ID"] = limit_df["emitent_ID"].fillna("").replace("", "—")
    limit_df["P_issuer"] = limit_df["P_issuer"].fillna("").replace("", "—")
    limit_df["стоимость в рублях"] = pd.to_numeric(limit_df["стоимость в рублях"], errors="coerce")
    return limit_df


def dataframe_to_portfolio_excel_bytes(details_df: pd.DataFrame, reports: dict[str, pd.DataFrame]) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        sheet_name = "Портфель"
        startrow = 0
        sections = [
            ("Итого", reports.get("totals", pd.DataFrame())),
            ("Валютный состав", reports.get("currency_composition", pd.DataFrame())),
            ("Состав инструментов", reports.get("type_composition", pd.DataFrame())),
            ("Состав эмитентов", reports.get("emitter_composition", pd.DataFrame())),
            ("Инструменты", details_df),
        ]
        for title, section_df in sections:
            prepared_section = _prepare_portfolio_excel_section(section_df)
            pd.DataFrame({title: []}).to_excel(
                writer,
                index=False,
                sheet_name=sheet_name,
                startrow=startrow,
            )
            startrow += 1
            header_row = startrow + 1
            prepared_section.to_excel(
                writer,
                index=False,
                sheet_name=sheet_name,
                startrow=startrow,
            )
            _format_portfolio_excel_section(writer.sheets[sheet_name], prepared_section, header_row)
            startrow += len(prepared_section) + 3

        limit_sheet_name = "Limit_reqest"
        limit_df = _prepare_portfolio_excel_section(build_portfolio_limit_request_df(details_df))
        limit_df.to_excel(writer, index=False, sheet_name=limit_sheet_name)
        _format_portfolio_excel_section(writer.sheets[limit_sheet_name], limit_df, 1)
    return output.getvalue()



# ---------------------------
# Bonds Market Change view
# ---------------------------
