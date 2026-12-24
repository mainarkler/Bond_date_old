"""Server-side Sell Stress calculations for shares and bonds."""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache

import pandas as pd
import requests

import sell_stress as engine
from services.bond_analytics import isin_to_secid, resolve_share_identifier_to_isin
from sell_stress_ui.data import ALL_STOCK_INDEX_CODES, fetch_index_membership_by_isin
from sell_stress_ui.reporting import build_share_batch_html_report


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
    if not 0 <= float(c_value) <= 1:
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
        result["PriceAfterSell"] = 100.0 * (1.0 - result["DeltaP"])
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



def calculate_sell_stress_batch(
    *,
    market_kind: str,
    entries: list[dict],
    use_all_stocks: bool,
    q_max: float,
    c_value: float,
    date_from: str,
    date_to: str,
    q_mode: str,
    q_points: int = 100,
) -> dict:
    market = market_kind.strip().lower()
    if market not in {"shares", "bonds"}:
        raise ValueError("Рынок должен быть shares или bonds.")
    if not 0 <= float(c_value) <= 1:
        raise ValueError("Коэффициент C должен быть от 0 до 1.")
    if date_from > date_to:
        raise ValueError("Дата начала периода позже даты окончания.")
    if q_mode not in {"linear", "log"}:
        raise ValueError("Режим Q должен быть linear или log.")

    if market == "shares":
        if use_all_stocks:
            ranking_universe = fetch_index_membership_by_isin(ALL_STOCK_INDEX_CODES)
            identifiers = sorted({str(value).strip().upper() for value in ranking_universe.get("ISIN", []).tolist() if str(value).strip()})
            entries = [{"identifier": value, "q_max": q_max} for value in identifiers]
        normalized = []
        unresolved = []
        for entry in entries:
            identifier = str(entry.get("identifier", "")).strip().upper()
            resolved = resolve_share_identifier_to_isin(identifier)
            if not resolved:
                unresolved.append(identifier)
                continue
            q_value = float(entry.get("q_max", q_max))
            if not 0 < q_value <= 100:
                unresolved.append(f"{identifier} (Q вне диапазона 0–100)")
                continue
            normalized.append({"ISIN": resolved, "Q_MAX": q_value})
        if not normalized:
            raise ValueError("Нет корректных акций для расчёта.")
        if len(normalized) > engine.MAX_SECURITIES_PER_RUN:
            raise ValueError(f"Слишком много бумаг. Лимит: {engine.MAX_SECURITIES_PER_RUN}.")
        secid_by_isin = {}
        for entry in normalized:
            try:
                secid_by_isin[entry["ISIN"]] = isin_to_secid(entry["ISIN"])
            except Exception as exc:
                unresolved.append(f'{entry["ISIN"]}: {exc}')
        payloads = engine.resolve_freefloat_batch(request_get, sorted(set(secid_by_isin.values())))
        delta_frames, meta_rows, freefloat_rows, errors = [], [], [], []
        for entry in normalized:
            isin = entry["ISIN"]
            secid = secid_by_isin.get(isin)
            if not secid:
                continue
            ff_payload = payloads.get(secid, {})
            freefloat_rows.append({
                "ISIN": isin, "SECID": secid, "FreeFloat": ff_payload.get("free_float"),
                "FreeFloatSource": ff_payload.get("source", ""), "FreeFloatError": ff_payload.get("error", ""),
            })
            if ff_payload.get("free_float") is None:
                errors.append({"isin": isin, "error": ff_payload.get("error") or "Free-float не найден"})
                continue
            try:
                q_vector = engine.build_q_vector(q_mode, entry["Q_MAX"], q_points=q_points)
                delta, meta = engine.calculate_share_delta_p(
                    request_get=request_get, isin_to_secid=lambda _isin, value=secid: value,
                    isin=isin, c_value=float(c_value), date_from=date_from,
                    q_values=q_vector, preloaded_freefloat=ff_payload,
                )
                delta_frames.append(delta.assign(ISIN=isin))
                meta_rows.append(meta)
            except Exception as exc:
                errors.append({"isin": isin, "error": str(exc)})
        combined = pd.concat(delta_frames, ignore_index=True) if delta_frames else pd.DataFrame(columns=["ISIN", "Q", "Q_RUB", "DeltaP"])
        ranking = fetch_index_membership_by_isin(ALL_STOCK_INDEX_CODES)
        if not combined.empty and not ranking.empty:
            combined = combined.merge(ranking, on="ISIN", how="left")
        html_report = build_share_batch_html_report(
            combined_delta_df=combined.reindex(columns=["ISIN", "Q", "Q_RUB", "DeltaP"]),
            meta_df=pd.DataFrame(meta_rows),
            ranking_df=ranking,
        )
        return {
            "items": combined.astype(object).where(pd.notna(combined), None).to_dict("records"),
            "meta": meta_rows, "freefloat": freefloat_rows, "unresolved": unresolved, "errors": errors,
            "csv_base64": __import__("base64").b64encode(combined.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
            "excel_base64": __import__("base64").b64encode(engine.dataframe_to_excel_bytes(combined, "delta_p")).decode("ascii"),
            "meta_csv_base64": __import__("base64").b64encode(pd.DataFrame(meta_rows).to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
            "meta_excel_base64": __import__("base64").b64encode(engine.dataframe_to_excel_bytes(pd.DataFrame(meta_rows), "meta")).decode("ascii"),
            "html_report_base64": __import__("base64").b64encode(html_report.encode("utf-8")).decode("ascii"),
            "count": len(combined),
        }

    normalized_bonds, invalid = [], []
    for entry in entries:
        isin = str(entry.get("identifier", "")).strip().upper()
        q_value = float(entry.get("q_max", q_max))
        if len(isin) != 12 or not q_value > 0:
            invalid.append(isin)
            continue
        normalized_bonds.append({"ISIN": isin, "Q_MAX": int(q_value)})
    if not normalized_bonds:
        raise ValueError("Нет корректных ISIN облигаций для расчёта.")
    if len(normalized_bonds) > engine.MAX_SECURITIES_PER_RUN:
        raise ValueError(f"Слишком много бумаг. Лимит: {engine.MAX_SECURITIES_PER_RUN}.")
    delta_frames, meta_rows, errors = [], [], []
    for entry in normalized_bonds:
        isin = entry["ISIN"]
        try:
            delta, meta = engine.calculate_bond_delta_p(
                request_get=request_get, secid=isin, c_value=float(c_value),
                date_from=date_from, date_to=date_to, q_mode=q_mode,
                q_max=entry["Q_MAX"], q_points=q_points,
            )
            delta_frames.append(delta.assign(ISIN=isin))
            meta_rows.append(meta)
        except Exception as exc:
            errors.append({"isin": isin, "error": str(exc)})
    combined = pd.concat(delta_frames, ignore_index=True) if delta_frames else pd.DataFrame(columns=["ISIN", "Q", "DeltaP_pct"])
    meta_frame = pd.DataFrame(meta_rows)
    return {
        "items": combined.astype(object).where(pd.notna(combined), None).to_dict("records"),
        "meta": meta_rows, "invalid_isins": invalid, "errors": errors, "count": len(combined),
        "csv_base64": __import__("base64").b64encode(combined.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
        "excel_base64": __import__("base64").b64encode(engine.dataframe_to_excel_bytes(combined, "delta_p")).decode("ascii"),
        "meta_csv_base64": __import__("base64").b64encode(meta_frame.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
        "meta_excel_base64": __import__("base64").b64encode(engine.dataframe_to_excel_bytes(meta_frame, "meta")).decode("ascii"),
    }
