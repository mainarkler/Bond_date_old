from __future__ import annotations

import base64
from datetime import date
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder

from services.vm_api_service import get_vm_quote
from services.bonds_market_change import build_bonds_market_change, fetch_traded_bonds
from services.company_news_analysis import get_company_news_analysis
from services.fundamental_engine import analyze_company_fundamentals
from services.signal_service import get_investment_signal
from services.news_service import NewsServiceError, get_news, get_news_by_date, get_news_by_isin
from services.emission_documents import extract_document, analyze_document, build_analysis_report
from services.moex_turnover import MoexTurnoverClient
from sell_stress_ui.service import SellStressRequest, calculate_price_impact
from sell_stress_ui.data import fetch_historical_index_memberships_for_isins

router = APIRouter(prefix="/api/v1")


class CompanyQuery(BaseModel):
    query: str = Field(min_length=1, max_length=120)


class SellStressShareRequest(BaseModel):
    isin: str = Field(min_length=12, max_length=12)
    secid: str = Field(min_length=1, max_length=32)
    volume: float = Field(gt=0)
    c_value: float = Field(gt=0)
    date_from: date
    q_mode: Literal["linear", "log"] = "linear"


class IndexHistoryRequest(BaseModel):
    isins: list[str] = Field(min_length=1, max_length=500)
    as_of_date: date
    index_codes: list[str] = Field(default_factory=lambda: ["IMOEX", "RTS"], max_length=20)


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
        return {
            "items": jsonable_encoder(frame.astype(object).where(pd.notna(frame), None).to_dict("records")),
            "count": len(frame),
            "errors": frame.attrs.get("errors", []),
            "date_from": date_from.isoformat(),
            "date_to": date_to.isoformat(),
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


@router.post("/company-analysis/signal")
async def company_signal(request: CompanyQuery) -> dict[str, Any]:
    return await get_investment_signal(request.query)


@router.post("/company-analysis/fundamental")
async def company_fundamental(request: CompanyQuery) -> dict[str, Any]:
    return await analyze_company_fundamentals(request.query)


@router.post("/sell-stress/share")
def sell_stress_share(request: SellStressShareRequest) -> dict[str, Any]:
    try:
        result, meta = calculate_price_impact(SellStressRequest(
            isin=request.isin.upper(),
            secid=request.secid.upper(),
            volume=request.volume,
            c_value=request.c_value,
            date_from=request.date_from.isoformat(),
            q_mode=request.q_mode,
        ))
        return {
            "meta": jsonable_encoder(meta),
            "items": jsonable_encoder(result.where(pd.notna(result), None).to_dict("records")),
            "count": len(result),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка расчёта Sell Stress: {exc}") from exc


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


@router.post("/index-membership/history")
def index_membership_history(request: IndexHistoryRequest) -> dict[str, Any]:
    try:
        frame = fetch_historical_index_memberships_for_isins(
            request.isins, request.as_of_date.isoformat(), tuple(code.upper() for code in request.index_codes)
        )
        return {
            "items": jsonable_encoder(frame.astype(object).where(pd.notna(frame), None).to_dict("records")),
            "count": len(frame),
        }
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
