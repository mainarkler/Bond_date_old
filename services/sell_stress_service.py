"""Server-side Sell Stress calculations for shares and bonds."""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache

import pandas as pd
import requests

import sell_stress as engine


def request_get(url: str, params: dict | None = None, timeout: int = 60):
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response


def calculate_sell_stress(
    *,
    market_kind: str,
    isin: str,
    secid: str,
    q_max: float,
    c_value: float,
    date_from: str,
    date_to: str,
    q_mode: str,
    q_points: int = 100,
) -> tuple[pd.DataFrame, dict]:
    market = market_kind.strip().lower()
    symbol = secid.strip().upper()
    if not symbol:
        raise ValueError("Укажите SECID.")
    if market not in {"shares", "bonds"}:
        raise ValueError("Рынок должен быть shares или bonds.")
    if not 0 < float(c_value) <= 1:
        raise ValueError("Коэффициент C должен быть больше 0 и не больше 1.")
    if float(q_max) <= 0:
        raise ValueError("Q max должен быть положительным.")
    if market == "shares" and float(q_max) > 100:
        raise ValueError("Для акций Q max не может превышать 100% free-float.")
    if market == "bonds" and float(q_max) > 1_000_000_000_000:
        raise ValueError("Для облигаций Q max превышает допустимый диапазон.")
    if not 2 <= int(q_points) <= engine.MAX_Q_POINTS_PER_SECURITY:
        raise ValueError(f"Количество точек должно быть от 2 до {engine.MAX_Q_POINTS_PER_SECURITY}.")
    if q_mode not in {"linear", "log"}:
        raise ValueError("Режим Q должен быть linear или log.")
    if date_from > date_to:
        raise ValueError("Дата начала периода позже даты окончания.")

    if market == "shares":
        normalized_isin = isin.strip().upper()
        if len(normalized_isin) != 12:
            raise ValueError("Для акций требуется корректный ISIN.")
        q_vector = engine.build_q_vector(q_mode, float(q_max), q_points=int(q_points))
        freefloat = engine.resolve_freefloat_batch(request_get, [symbol]).get(symbol)
        if not freefloat or freefloat.get("free_float") is None:
            raise ValueError(f"Не удалось определить free-float для {symbol}.")
        result, meta = engine.calculate_share_delta_p(
            request_get=request_get,
            isin_to_secid=lambda _isin: symbol,
            isin=normalized_isin,
            c_value=float(c_value),
            date_from=date_from,
            q_values=q_vector,
            preloaded_freefloat=freefloat,
        )
        result = result.copy()
        result["DrawdownPct"] = result["DeltaP"] * 100.0
        result["PriceAfterSell"] = float(meta["Close"]) * (1.0 - result["DeltaP"])
    else:
        result, meta = engine.calculate_bond_delta_p(
            request_get=request_get,
            secid=symbol,
            c_value=float(c_value),
            date_from=date_from,
            date_to=date_to,
            q_mode=q_mode,
            q_max=int(q_max),
            q_points=int(q_points),
        )
        result = result.copy()
        result["DrawdownPct"] = result["DeltaP_pct"] * 100.0
        result["PriceAfterSell"] = float(meta["Price"]) * (1.0 - result["DeltaP_pct"])

    result["CalculatedAtUtc"] = datetime.utcnow().isoformat(timespec="seconds")
    return result, meta
