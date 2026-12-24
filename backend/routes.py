from __future__ import annotations

import base64
import re
from io import BytesIO
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd
import requests
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder

from services.vm_api_service import get_vm_quote
from services.vm_report_service import build_vm_report
from services.bond_analytics import fetch_isins, get_bond_schedule, isin_format_valid, isin_checksum_valid, parse_portfolio_entries, build_portfolio_report, dataframe_to_portfolio_excel_bytes, resolve_market_security_profile, load_market_history_values, calculate_turnover_liquidity_stats, load_turnover_components_via_iss, request_get, parse_number
from services.bonds_market_change import build_bonds_market_change, fetch_traded_bonds
from services.company_news_analysis import get_company_news_analysis
from services.keyword_news_block import build_keyword_news_block_sync
from services.fundamental_engine import analyze_company_fundamentals
from services.signal_service import get_investment_signal
from services.news_service import NewsServiceError, get_news, get_news_by_date, get_news_by_isin
from services.emission_documents import extract_document, analyze_document, build_analysis_report
from services.moex_turnover import MoexTurnoverClient
from services.sell_stress_service import calculate_sell_stress, calculate_sell_stress_batch
from services.index_analytics_service import fetch_index_weights
from services.repo_service import build_repo_report, read_repo_upload
from sell_stress_ui.data import fetch_historical_index_memberships_for_isins, fetch_index_membership_for_tickers

router = APIRouter(prefix="/api/v1")


class CompanyQuery(BaseModel):
    query: str = Field(min_length=1, max_length=120)


class CompanyKeywordQuery(BaseModel):
    keyword: str = Field(min_length=1, max_length=120)
    depth_days: int = Field(default=30, ge=7, le=365)
    summary_variants: int = Field(default=3, ge=3, le=5)


class SellStressRequestModel(BaseModel):
    market_kind: Literal["shares", "bonds"] = "shares"
    isin: str = Field(default="", max_length=12)
    secid: str = Field(min_length=1, max_length=32)
    q_max: float = Field(gt=0)
    c_value: float = Field(gt=0, le=1)
    date_from: date
    date_to: date
    q_mode: Literal["linear", "log"] = "log"
    q_points: int = Field(default=100, ge=2, le=1000)


class SellStressBatchRequest(BaseModel):
    market_kind: Literal["shares", "bonds"] = "shares"
    entries: list[dict[str, Any]] = Field(default_factory=list, max_length=1000)
    use_all_stocks: bool = False
    q_max: float = Field(default=10, gt=0)
    c_value: float = Field(default=1, ge=0, le=1)
    date_from: date
    date_to: date
    q_mode: Literal["linear", "log"] = "log"
    q_points: int = Field(default=200, ge=2, le=1000)

class VmReportRequest(BaseModel):
    trade_name: str = Field(min_length=1, max_length=80)
    quantity: int = Field(default=1, ge=0, le=100000000)


class IsinBatchRequest(BaseModel):
    isins: list[str] = Field(min_length=1, max_length=500)
    overnight: bool = False
    extra_days: int = Field(default=2, ge=2, le=366)
    only_orange: bool = False


class CalendarRequest(BaseModel):
    raw_text: str = Field(min_length=1, max_length=100_000)


class PortfolioReportRequest(BaseModel):
    raw_text: str = Field(min_length=1, max_length=100_000)


class TurnoverExportRequest(BaseModel):
    identifiers: list[str] = Field(min_length=1, max_length=200)
    market_kind: Literal['shares', 'bonds'] = 'shares'
    date_from: date
    date_to: date
    include_ndm: bool = True
    include_liquidity_stats: bool = False


class MoexTurnoverPortfolioRequest(BaseModel):
    identifiers: list[str] = Field(min_length=1, max_length=200)
    market_kind: Literal["shares", "bonds"] = "shares"
    date_from: date
    date_to: date
    group_by_indices: bool = True

class IndexHistoryRequest(BaseModel):
    isins: list[str] = Field(min_length=1, max_length=500)
    as_of_date: date
    index_codes: list[str] = Field(default_factory=lambda: ["IMOEX", "RTSI"], max_length=20)

class IndexAnalyticsRequest(BaseModel):
    # Supports one date, a date range, or an explicit list of dates.
    index_codes: list[str] = Field(default_factory=lambda: ["IMOEX"], min_length=1, max_length=20)
    date_from: date
    date_to: date
    requested_dates: list[date] | None = Field(default=None, max_length=100)


@router.post("/repo/check")
def repo_check(request: IsinBatchRequest) -> dict[str, Any]:
    try:
        return jsonable_encoder(build_repo_report(request.isins, overnight=request.overnight, extra_days=request.extra_days, only_orange=request.only_orange))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка REPO-претрейд: {exc}") from exc

@router.post("/repo/upload")
async def repo_upload(file: UploadFile = File(...), overnight: bool = Form(False), extra_days: int = Form(2), only_orange: bool = Form(False)) -> dict[str, Any]:
    filename = file.filename or 'upload.csv'
    data = await file.read()
    if not data: raise HTTPException(status_code=400, detail='Загруженный файл пуст.')
    if len(data) > 20 * 1024 * 1024: raise HTTPException(status_code=413, detail='Размер файла превышает 20 МБ.')
    try:
        isins = await run_in_threadpool(read_repo_upload, data, filename)
        result = await run_in_threadpool(build_repo_report, isins, overnight=overnight, extra_days=extra_days, only_orange=only_orange)
        return jsonable_encoder(result)
    except ValueError as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc: raise HTTPException(status_code=502, detail=f"Ошибка обработки REPO-файла: {exc}") from exc

@router.post("/calendar")
def payment_calendar(request: CalendarRequest) -> dict[str, Any]:
    entries, invalid_rows, errors = [], [], []
    for line in request.raw_text.splitlines():
        value = line.strip()
        if not value: continue
        parts = [part.strip() for part in re.split(r'[,.;|/\\t]+', value) if part.strip()]
        isin = parts[0].upper() if parts else ''
        amount = parse_number(parts[1]) if len(parts) > 1 else 1.0
        if amount is None or amount <= 0: amount = 1.0
        if not isin_format_valid(isin) or not isin_checksum_valid(isin):
            invalid_rows.append(value)
            continue
        entries.append({"ISIN": isin, "Amount": float(amount)})
    if not entries: raise HTTPException(status_code=422, detail={"message": "Нет корректных ISIN для построения календаря.", "invalid_rows": invalid_rows})
    timeline_data, all_dates = {}, set()
    today_value = datetime.today().date()
    for entry in entries:
        isin, amount = entry["ISIN"], entry["Amount"]
        try:
            schedule = get_bond_schedule(isin)
        except Exception as exc:
            errors.append({"isin": isin, "error": str(exc)})
            continue
        row, maturity_date = {}, None
        for key in ("Дата погашения", "Дата оферты Put", "Дата оферты Call"):
            event_date = schedule.get(key)
            if event_date:
                try: parsed = pd.to_datetime(event_date).date()
                except Exception: parsed = None
                if parsed and (maturity_date is None or parsed < maturity_date): maturity_date = parsed
                if parsed and parsed >= today_value: all_dates.add(str(event_date))
        for coupon_date_value, coupon_value in (schedule.get("Купоны", {}) or {}).items():
            try: coupon_date = pd.to_datetime(coupon_date_value).date()
            except Exception: continue
            if coupon_date < today_value or (maturity_date and coupon_date > maturity_date): continue
            all_dates.add(str(coupon_date_value))
            if coupon_value is not None:
                row[str(coupon_date_value)] = row.get(str(coupon_date_value), 0) + float(coupon_value) * amount
        facevalue = parse_number(schedule.get("Номинал"))
        for key in ("Дата погашения", "Дата оферты Put", "Дата оферты Call"):
            event_date = schedule.get(key)
            if event_date and facevalue is not None:
                try: parsed = pd.to_datetime(event_date).date()
                except Exception: parsed = None
                if parsed and parsed >= today_value:
                    row[str(event_date)] = row.get(str(event_date), 0) + facevalue * amount
        timeline_data[isin] = row
    sorted_dates = sorted(all_dates)
    timeline = pd.DataFrame(index=[entry["ISIN"] for entry in entries], columns=sorted_dates, dtype=float)
    for isin, row in timeline_data.items():
        for event_date, amount in row.items():
            timeline.loc[isin, event_date] = amount
    display = timeline.copy()
    display.insert(0, "ISIN", display.index)
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer: timeline.to_excel(writer, sheet_name="calendar")
    safe = display.astype(object).where(pd.notna(display), None)
    return {
        "items": jsonable_encoder(safe.to_dict("records")),
        "count": len(display), "invalid_rows": invalid_rows, "errors": errors,
        "excel_base64": base64.b64encode(output.getvalue()).decode("ascii"),
        "csv_base64": base64.b64encode(display.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
    }
@router.post("/portfolio/report")
def portfolio_report(request: PortfolioReportRequest) -> dict[str, Any]:
    entries, invalid_rows = parse_portfolio_entries(request.raw_text)
    if not entries: raise HTTPException(status_code=422, detail={"message": "Нет корректных строк портфеля.", "invalid_rows": invalid_rows})
    try:
        details, reports, errors = build_portfolio_report(entries)
        excel = dataframe_to_portfolio_excel_bytes(details, reports)
        safe_details = details.astype(object).where(pd.notna(details), None)
        safe_reports = {key: value.astype(object).where(pd.notna(value), None).to_dict('records') for key, value in reports.items()}
        return {
            "items": jsonable_encoder(safe_details.to_dict("records")),
            "reports": jsonable_encoder(safe_reports),
            "count": len(details),
            "invalid_rows": invalid_rows,
            "errors": errors,
            "excel_base64": base64.b64encode(excel).decode("ascii"),
            "csv_base64": base64.b64encode(details.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка расчёта портфеля: {exc}") from exc

@router.get("/market-statistics")
def market_statistics(identifier: str, market_kind: Literal['shares','bonds'], date_from: date, date_to: date) -> dict[str, Any]:
    if date_from > date_to: raise HTTPException(status_code=422, detail="Дата начала периода позже даты окончания.")
    try:
        profile = resolve_market_security_profile(identifier, market_kind)
        history = load_market_history_values(profile['secid'], market_kind, date_from.isoformat(), date_to.isoformat())
        stats = calculate_turnover_liquidity_stats(history)
        from io import BytesIO
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            history.to_excel(writer, index=False, sheet_name='История')
            stats.to_excel(writer, index=False, sheet_name='Статистика')
        safe_history = history.astype(object).where(pd.notna(history), None)
        return {
            "profile": jsonable_encoder(profile),
            "items": jsonable_encoder(safe_history.to_dict("records")),
            "statistics": jsonable_encoder(stats.astype(object).where(pd.notna(stats), None).to_dict("records")),
            "count": len(history),
            "csv_base64": base64.b64encode(history.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
            "excel_base64": base64.b64encode(output.getvalue()).decode("ascii"),
        }
    except ValueError as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc: raise HTTPException(status_code=502, detail=f"Ошибка статистики MOEX: {exc}") from exc

@router.post("/turnover-export")
def turnover_export(request: TurnoverExportRequest) -> dict[str, Any]:
    if request.date_from > request.date_to:
        raise HTTPException(status_code=422, detail="Дата начала периода позже даты окончания.")
    frames, totals, stats, errors = [], [], [], []
    for identifier in dict.fromkeys(v.strip().upper() for v in request.identifiers if v.strip()):
        try:
            profile = resolve_market_security_profile(identifier, request.market_kind)
            daily, summary = load_turnover_components_via_iss(profile["secid"], request.market_kind, request.date_from.isoformat(), request.date_to.isoformat())
            if daily.empty:
                errors.append({"identifier": identifier, "error": "Нет данных за период"})
                continue
            daily = daily.copy()
            daily.insert(1, "INPUT", identifier)
            daily["ISIN"] = profile.get("isin", "")
            daily["SHORTNAME"] = profile.get("shortname", "") or profile["secid"]
            for col in ["REGULAR", "SPEQ", "NDM"]:
                if col not in daily.columns:
                    daily[col] = 0.0
                daily[col] = pd.to_numeric(daily[col], errors="coerce").fillna(0.0)
            daily["Оборот, ₽"] = daily[["REGULAR", "SPEQ", "NDM"]].sum(axis=1)
            if request.include_liquidity_stats:
                values = daily["Оборот, ₽"]
                stats.append({
                    "INPUT": identifier, "SECID": profile["secid"], "ISIN": profile.get("isin", ""),
                    "Название": profile.get("shortname", ""), "Период с": request.date_from.isoformat(),
                    "Период по": request.date_to.isoformat(), "Торговых дней": int(daily["TRADEDATE"].nunique()),
                    "ADTV, ₽": float(values.mean()), "MDTV, ₽": float(values.median()),
                })
            if not request.include_ndm:
                daily = daily.drop(columns=["SPEQ", "NDM"], errors="ignore")
            frames.append(daily)
            totals.append({"identifier": identifier, "secid": profile["secid"], **summary})
        except Exception as exc:
            errors.append({"identifier": identifier, "error": str(exc)})
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    stats_df = pd.DataFrame(stats)
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        combined.to_excel(writer, index=False, sheet_name="Обороты")
        if request.include_liquidity_stats:
            stats_df.to_excel(writer, index=False, sheet_name="ADTV_MDTV")
        pd.DataFrame(totals).to_excel(writer, index=False, sheet_name="Итого")
    safe_combined = combined.astype(object).where(pd.notna(combined), None)
    return {
        "items": jsonable_encoder(safe_combined.to_dict("records")),
        "totals": jsonable_encoder(totals),
        "statistics": jsonable_encoder(stats_df.astype(object).where(pd.notna(stats_df), None).to_dict("records")) if not stats_df.empty else [],
        "count": len(combined),
        "errors": errors,
        "excel_base64": base64.b64encode(output.getvalue()).decode("ascii"),
        "csv_base64": base64.b64encode(combined.to_csv(index=False).encode("utf-8-sig")).decode("ascii") if not combined.empty else "",
        "statistics_csv_base64": base64.b64encode(stats_df.to_csv(index=False).encode("utf-8-sig")).decode("ascii") if not stats_df.empty else "",
    }


@router.get("/diagnostics/moex")
def diagnose_moex_connection() -> dict[str, Any]:
    """Check outbound connectivity from this Render instance to public MOEX ISS."""
    url = "https://iss.moex.com/iss/engines/futures/markets/forts/securities.json"
    try:
        response = requests.get(
            url,
            params={"iss.meta": "off", "iss.only": "securities", "securities.columns": "SECID"},
            timeout=(5, 8),
            headers={"User-Agent": "BondDate-Connectivity-Check/1.0"},
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("securities", {}).get("data", [])
        return {
            "ok": True,
            "service": "MOEX ISS",
            "http_status": response.status_code,
            "contracts_received": len(rows),
            "message": "Render успешно получил ответ от MOEX ISS.",
        }
    except requests.exceptions.ConnectTimeout:
        return {
            "ok": False, "service": "MOEX ISS",
            "error_type": "ConnectTimeout",
            "message": "Render не смог установить соединение с iss.moex.com за 5 секунд.",
        }
    except requests.exceptions.ReadTimeout:
        return {
            "ok": False, "service": "MOEX ISS",
            "error_type": "ReadTimeout",
            "message": "MOEX принял соединение, но не ответил за 8 секунд.",
        }
    except requests.RequestException as exc:
        return {
            "ok": False, "service": "MOEX ISS",
            "error_type": type(exc).__name__,
            "message": str(exc)[:500],
        }
    except (ValueError, KeyError, TypeError) as exc:
        return {
            "ok": False, "service": "MOEX ISS",
            "error_type": type(exc).__name__,
            "message": f"Ответ MOEX получен, но не удалось разобрать JSON: {exc}",
        }


@router.post("/vm/report")
def vm_report(request: VmReportRequest) -> dict[str, Any]:
    try:
        return jsonable_encoder(build_vm_report(request.trade_name, request.quantity))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка формирования VM-отчёта: {exc}") from exc

@router.get("/vm")
def vm_quote(
    trade_name: str = Query(min_length=1, max_length=80),
    quantity: int = Query(default=1, ge=0, le=10_000_000),
) -> dict[str, Any]:
    try:
        return get_vm_quote(trade_name, quantity)
    except (ValueError, LookupError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Не удалось получить котировку MOEX: {exc}") from exc


@router.get("/bonds-market-change")
def bonds_market_change(date_from: date, date_to: date) -> dict[str, Any]:
    if date_from > date_to:
        raise HTTPException(status_code=422, detail="Дата начала периода позже даты окончания.")
    try:
        bonds = fetch_traded_bonds()
        frame = build_bonds_market_change(bonds, date_from, date_to)
        display = frame.rename(columns={"EMITENT_TITLE": "Emitent Name", "EMITENT_INN": "INN", "SHORTNAME": "Название облигации", "DURATION_DAYS": "Дюрация, дни", "TURNOVER_RUB": "Оборот, ₽", "PRICE_FROM": "Цена Data From", "PRICE_TO": "Цена Data To"})
        columns = ["SECID", "ISIN", "Emitent Name", "INN", "Название облигации", "Дюрация, дни", "Оборот, ₽", "Цена Data From", "Цена Data To"]
        display = display[[column for column in columns if column in display.columns]]
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            display.to_excel(writer, index=False, sheet_name="Bonds Market Change")
        safe = display.astype(object).where(pd.notna(display), None)
        return {
            "items": jsonable_encoder(safe.to_dict("records")), "count": len(display),
            "errors": frame.attrs.get("errors", []), "date_from": date_from.isoformat(), "date_to": date_to.isoformat(),
            "excel_base64": base64.b64encode(output.getvalue()).decode("ascii"),
            "csv_base64": base64.b64encode(display.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка загрузки Bonds Market Change: {exc}") from exc

@router.get("/news")
def latest_news(
    date_value: date | None = Query(default=None, alias="date"),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    try:
        items = get_news_by_date(date_value.isoformat()) if date_value else get_news(limit=limit)
        return {"items": jsonable_encoder(items), "count": len(items)}
    except NewsServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/news/isin/{isin}")
def news_for_isin(isin: str, days: int = Query(default=7, ge=0, le=365)) -> dict[str, Any]:
    try:
        return jsonable_encoder(get_news_by_isin(isin, days=days))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NewsServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/company-analysis")
async def company_analysis(request: CompanyQuery) -> dict[str, Any]:
    return await get_company_news_analysis(request.query)


@router.post("/company-analysis/keyword")
def company_keyword_analysis(request: CompanyKeywordQuery) -> dict[str, Any]:
    try:
        return jsonable_encoder(build_keyword_news_block_sync(request.keyword, request.depth_days, request.summary_variants))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка новостного AI-анализа: {exc}") from exc

@router.post("/company-analysis/signal")
async def company_signal(request: CompanyQuery) -> dict[str, Any]:
    return await get_investment_signal(request.query)


@router.post("/company-analysis/fundamental")
async def company_fundamental(request: CompanyQuery) -> dict[str, Any]:
    return await analyze_company_fundamentals(request.query)


@router.post("/sell-stress/calculate")
def sell_stress_calculate(request: SellStressRequestModel) -> dict[str, Any]:
    try:
        result, meta = calculate_sell_stress(
            market_kind=request.market_kind, isin=request.isin, secid=request.secid,
            q_max=request.q_max, c_value=request.c_value,
            date_from=request.date_from.isoformat(), date_to=request.date_to.isoformat(),
            q_mode=request.q_mode, q_points=request.q_points,
        )
        safe = result.astype(object).where(pd.notna(result), None)
        return {
            "market_kind": request.market_kind, "meta": jsonable_encoder(meta),
            "items": jsonable_encoder(safe.to_dict("records")), "count": len(result),
            "csv_base64": base64.b64encode(result.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка расчёта Sell Stress: {exc}") from exc
@router.post("/sell-stress/batch")
def sell_stress_batch(request: SellStressBatchRequest) -> dict[str, Any]:
    try:
        payload = calculate_sell_stress_batch(
            market_kind=request.market_kind, entries=request.entries, use_all_stocks=request.use_all_stocks,
            q_max=request.q_max, c_value=request.c_value, date_from=request.date_from.isoformat(),
            date_to=request.date_to.isoformat(), q_mode=request.q_mode, q_points=request.q_points,
        )
        return jsonable_encoder(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка пакетного Sell Stress: {exc}") from exc

@router.get("/moex-turnover/{secid}")
def moex_turnover(
    secid: str,
    date_from: date,
    date_to: date,
    market_kind: Literal["shares", "bonds"] = "shares",
) -> dict[str, Any]:
    if date_from > date_to:
        raise HTTPException(status_code=422, detail="Дата начала периода позже даты окончания.")
    try:
        client = MoexTurnoverClient()
        result = client.get_turnover(secid.upper(), date_from.isoformat(), date_to.isoformat(), market_kind)
        return jsonable_encoder(result)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка загрузки оборота MOEX: {exc}") from exc


@router.post("/moex-turnover/portfolio")
def moex_turnover_portfolio(request: MoexTurnoverPortfolioRequest) -> dict[str, Any]:
    if request.date_from > request.date_to:
        raise HTTPException(status_code=422, detail="Дата начала периода позже даты окончания.")
    frames, errors = [], []
    client = MoexTurnoverClient(timeout=30, limit=100)
    for identifier in dict.fromkeys(value.strip().upper() for value in request.identifiers if value.strip()):
        try:
            profile = resolve_market_security_profile(identifier, request.market_kind)
            daily = client.fetch_combined_daily(
                profile["secid"], request.date_from.isoformat(), request.date_to.isoformat(),
                market_kind=request.market_kind,
            )
            if daily.empty:
                errors.append({"identifier": identifier, "error": "MOEX не вернул данные за период"})
                continue
            daily = daily.copy()
            daily["TRADEDATE"] = pd.to_datetime(daily["TRADEDATE"], errors="coerce")
            daily = daily.dropna(subset=["TRADEDATE"])
            for col in ["REGULAR", "SPEQ", "NDM", "HISTORY_VALUE", "TOTAL_TRADES"]:
                if col not in daily.columns:
                    daily[col] = 0.0
                daily[col] = pd.to_numeric(daily[col], errors="coerce").fillna(0.0)
            if "SECID" not in daily.columns:
                daily["SECID"] = profile["secid"]
            daily["INPUT"] = identifier
            daily["ISIN"] = profile.get("isin", "")
            daily["SHORTNAME"] = profile.get("shortname", "") or profile["secid"]
            daily["Оборот, ₽"] = daily[["REGULAR", "SPEQ", "NDM"]].sum(axis=1)
            frames.append(daily)
        except Exception as exc:
            errors.append({"identifier": identifier, "error": str(exc)})
    details = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if details.empty:
        raise HTTPException(status_code=502, detail={"message": "Не удалось получить обороты ни по одному инструменту.", "errors": errors})
    details["SECID"] = details["SECID"].astype(str).str.upper()
    details = details.drop_duplicates(subset=["SECID", "TRADEDATE"])
    portfolio_daily = details.groupby("TRADEDATE", as_index=False)["Оборот, ₽"].sum().sort_values("TRADEDATE")
    totals = details.groupby(["SECID", "ISIN", "SHORTNAME"], as_index=False).agg(
        **{"Оборот всего, ₽": ("Оборот, ₽", "sum"), "Regular, ₽": ("REGULAR", "sum"),
           "SPEQ, ₽": ("SPEQ", "sum"), "NDM, ₽": ("NDM", "sum")}
    ).sort_values("Оборот всего, ₽", ascending=False)
    membership_detail = pd.DataFrame(columns=["SECID", "ISIN", "Название", "Индекс"])
    index_daily = pd.DataFrame(columns=["TRADEDATE", "Индекс", "Оборот, ₽"])
    index_summary = pd.DataFrame(columns=["Индекс", "Оборот, ₽"])
    if request.group_by_indices and request.market_kind == "shares":
        try:
            tickers = tuple(sorted(details["SECID"].astype(str).str.upper().unique()))
            membership = fetch_index_membership_for_tickers(("IMOEX", "MOEXBMI", "MOEXBC"), tickers)
            if not membership.empty and "ISIN" in membership.columns:
                membership = membership.copy()
                membership["ISIN"] = membership["ISIN"].astype(str).str.upper().str.strip()
                membership["Indices"] = membership.get("Indices", "").fillna("").astype(str)
                isin_to_indices = dict(zip(membership["ISIN"], membership["Indices"]))
                ticker_to_indices = dict(zip(membership.get("Ticker", pd.Series(dtype=str)), membership["Indices"]))
                index_rows, member_rows = [], []
                for _, row in details.iterrows():
                    isin_value = str(row.get("ISIN", "") or "").upper().strip()
                    ticker_value = str(row.get("SECID", "") or "").upper().strip()
                    indices_value = isin_to_indices.get(isin_value, "") or ticker_to_indices.get(ticker_value, "")
                    for index_name in [value.strip() for value in indices_value.split(";") if value.strip()]:
                        index_rows.append({"TRADEDATE": row["TRADEDATE"], "Индекс": index_name, "Оборот, ₽": float(row["Оборот, ₽"]), "SECID": ticker_value})
                        member_rows.append({"SECID": ticker_value, "ISIN": isin_value, "Название": row.get("SHORTNAME", ""), "Индекс": index_name})
                if member_rows:
                    membership_detail = pd.DataFrame(member_rows).drop_duplicates()
                if index_rows:
                    index_daily = pd.DataFrame(index_rows).groupby(["TRADEDATE", "Индекс"], as_index=False)["Оборот, ₽"].sum().sort_values(["TRADEDATE", "Индекс"])
                    index_summary = index_daily.groupby("Индекс", as_index=False)["Оборот, ₽"].sum().sort_values("Оборот, ₽", ascending=False)
        except Exception as exc:
            errors.append({"identifier": "index-membership", "error": str(exc)})
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        details.to_excel(writer, index=False, sheet_name="Дневная детализация")
        totals.to_excel(writer, index=False, sheet_name="По инструментам")
        portfolio_daily.to_excel(writer, index=False, sheet_name="Портфель по дням")
        membership_detail.to_excel(writer, index=False, sheet_name="Состав индексов")
        index_daily.to_excel(writer, index=False, sheet_name="Индексы по дням")
        index_summary.to_excel(writer, index=False, sheet_name="Сводка индексов")
        from openpyxl.chart import LineChart, Reference
        dashboard = writer.book.create_sheet("Дашборд", 0)
        dashboard.append(["Показатель", "Значение"])
        dashboard.append(["Период с", request.date_from.isoformat()])
        dashboard.append(["Период по", request.date_to.isoformat()])
        dashboard.append(["Тип рынка", request.market_kind])
        dashboard.append(["Инструментов с данными", int(details["SECID"].nunique())])
        dashboard.append(["Торговых дней", int(portfolio_daily["TRADEDATE"].nunique())])
        dashboard.append(["Совокупный оборот, ₽", float(details["Оборот, ₽"].sum())])
        if len(portfolio_daily):
            chart = LineChart()
            chart.title = "Совокупный дневной оборот"
            chart.y_axis.title = "Оборот, ₽"
            chart.x_axis.title = "Дата"
            chart.add_data(Reference(writer.sheets["Портфель по дням"], min_col=2, min_row=1, max_row=writer.sheets["Портфель по дням"].max_row), titles_from_data=True)
            chart.set_categories(Reference(writer.sheets["Портфель по дням"], min_col=1, min_row=2, max_row=writer.sheets["Портфель по дням"].max_row))
            dashboard.add_chart(chart, "D2")
    def safe_records(frame: pd.DataFrame) -> list[dict]:
        return jsonable_encoder(frame.astype(object).where(pd.notna(frame), None).to_dict("records")) if not frame.empty else []
    return {
        "items": safe_records(details), "count": len(details), "errors": errors,
        "totals_by_security": safe_records(totals), "portfolio_daily": safe_records(portfolio_daily),
        "index_membership": safe_records(membership_detail), "index_daily": safe_records(index_daily),
        "index_summary": safe_records(index_summary),
        "total_turnover": float(details["Оборот, ₽"].sum()),
        "excel_base64": base64.b64encode(output.getvalue()).decode("ascii"),
        "csv_base64": base64.b64encode(details.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
    }


@router.post("/index-analytics/matrix")
def index_analytics_matrix(request: IndexAnalyticsRequest) -> dict[str, Any]:
    if request.date_from > request.date_to:
        raise HTTPException(status_code=422, detail="Дата начала периода позже даты окончания.")
    try:
        frames, errors = [], []
        dates = [value.isoformat() for value in request.requested_dates] if request.requested_dates else None
        for code in dict.fromkeys(value.strip().upper() for value in request.index_codes if value.strip()):
            try:
                frame = fetch_index_weights(request_get, code, request.date_from.isoformat(), request.date_to.isoformat(), dates)
                if not frame.empty: frame["Index"] = code; frames.append(frame)
            except Exception as exc: errors.append({"index": code, "error": str(exc)})
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Date", "ISIN", "Tiker", "Weight", "Index"])
        safe = combined.astype(object).where(pd.notna(combined), None)
        matrix = combined.pivot_table(index=["ISIN", "Tiker"], columns=["Date", "Index"], values="Weight", aggfunc="last").reset_index() if not combined.empty else pd.DataFrame()
        if not matrix.empty:
            matrix.columns = ["ISIN" if column == "ISIN" else "Ticker" if column == "Tiker" else f"{column[0]} | {column[1]}" for column in matrix.columns]
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            combined.to_excel(writer, index=False, sheet_name="История состава")
            matrix.to_excel(writer, index=False, sheet_name="Матрица весов")
        matrix_safe = matrix.astype(object).where(pd.notna(matrix), None) if not matrix.empty else matrix
        return {
            "items": jsonable_encoder(safe.to_dict("records")),
            "matrix": jsonable_encoder(matrix_safe.to_dict("records")) if not matrix_safe.empty else [],
            "count": len(combined),
            "dates": sorted({str(value) for value in combined["Date"].dropna().tolist()}) if not combined.empty else [],
            "errors": errors,
            "excel_base64": base64.b64encode(output.getvalue()).decode("ascii"),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка построения матрицы индексов: {exc}") from exc
@router.post("/index-membership/history")
def index_membership_history(request: IndexHistoryRequest) -> dict[str, Any]:
    try:
        requested = list(dict.fromkeys(value.strip().upper() for value in request.isins if value.strip()))
        invalid = [value for value in requested if not isin_format_valid(value) or not isin_checksum_valid(value)]
        valid = [value for value in requested if value not in invalid]
        if not valid:
            raise HTTPException(status_code=422, detail={"message": "Нет корректных ISIN.", "invalid_isins": invalid})
        frame = fetch_historical_index_memberships_for_isins(
            valid, request.as_of_date.isoformat(), tuple(code.upper() for code in request.index_codes)
        )
        detail = frame.copy()
        summary_columns = ["ISIN", "Ticker", "Index count", "Index codes", "Snapshot dates"]
        if detail.empty:
            summary = pd.DataFrame(columns=summary_columns)
        else:
            summary = detail.groupby(["ISIN", "Ticker"], as_index=False).agg(
                **{
                    "Index count": ("Index code", "nunique"),
                    "Index codes": ("Index code", lambda values: ", ".join(sorted(set(values)))),
                    "Snapshot dates": ("Snapshot date", lambda values: ", ".join(sorted({str(v) for v in values}))),
                }
            )
        summary = pd.DataFrame({"ISIN": valid}).merge(summary, on="ISIN", how="left")
        for column, default in [("Ticker", ""), ("Index count", 0), ("Index codes", ""), ("Snapshot dates", "")]:
            if column not in summary.columns:
                summary[column] = default
            summary[column] = summary[column].fillna(default)
        summary["Index count"] = summary["Index count"].astype(int)
        summary = summary[summary_columns].sort_values(["Index count", "ISIN"], ascending=[False, True])
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            detail.to_excel(writer, index=False, sheet_name="Состав индексов")
            summary.to_excel(writer, index=False, sheet_name="Сводка по ISIN")
        detail_safe = detail.astype(object).where(pd.notna(detail), None)
        summary_safe = summary.astype(object).where(pd.notna(summary), None)
        return {
            "items": jsonable_encoder(detail_safe.to_dict("records")),
            "summary": jsonable_encoder(summary_safe.to_dict("records")),
            "count": len(detail), "requested_count": len(valid), "invalid_isins": invalid,
            "failed_indices": frame.attrs.get("failed_indices", []),
            "failed_isins": frame.attrs.get("failed_isins", []),
            "excel_base64": base64.b64encode(output.getvalue()).decode("ascii"),
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка загрузки состава индексов: {exc}") from exc


@router.post("/emission-documents/analyze")
async def emission_document_analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = file.filename or "document"
    if not filename.lower().endswith((".pdf", ".docx")):
        raise HTTPException(status_code=415, detail="Поддерживаются только PDF и DOCX.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Загруженный файл пуст.")
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Размер файла превышает 30 МБ.")
    try:
        document = await run_in_threadpool(extract_document, data, filename)
        analysis = await run_in_threadpool(analyze_document, document)
        pdf = await run_in_threadpool(build_analysis_report, document, analysis)
        return {
            "filename": filename,
            "file_type": document.file_type,
            "pages": len(document.pages),
            "extraction": [
                {"page": page.page, "method": page.method, "confidence": page.confidence}
                for page in document.pages
            ],
            "analysis": jsonable_encoder(analysis),
            "report_pdf_base64": base64.b64encode(pdf).decode("ascii"),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось обработать документ: {exc}") from exc
