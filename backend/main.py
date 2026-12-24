from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.routes import router as api_router

app = FastAPI(
    title="Bond Date API",
    version="2.0.0",
    description="Backend API for the Bond Date financial analytics platform.",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

origins = [
    value.strip()
    for value in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if value.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
app.include_router(api_router)

MODULES = [
    {"id": "repo", "name": "РЕПО-претрейд", "group": "Инструменты", "description": "Проверка ISIN, ключевых дат и параметров бумаг для сделок РЕПО."},
    {"id": "bonds-market-change", "name": "Bonds Market Change", "group": "Рынок", "description": "Изменение цен, оборот и дюрация торгуемых облигаций MOEX."},
    {"id": "calendar", "name": "Календарь выплат", "group": "Инструменты", "description": "Купоны, погашения и корпоративные события портфеля."},
    {"id": "portfolio", "name": "Портфель по ISIN", "group": "Инструменты", "description": "Оценка смешанного портфеля акций и облигаций."},
    {"id": "variation-margin", "name": "Вариационная маржа", "group": "Инструменты", "description": "Расчёт VM по фьючерсам FORTS."},
    {"id": "sell-stress", "name": "Sell Stress", "group": "Риск", "description": "Оценка рыночного воздействия продаж акций и облигаций."},
    {"id": "index-analytics", "name": "Состав индексов", "group": "Рынок", "description": "Исторический состав индексов и матрица весов."},
    {"id": "moex-turnover", "name": "MOEX turnover", "group": "Рынок", "description": "Обороты сделок MOEX: regular, SPEQ и NDM."},
    {"id": "turnover-export", "name": "Выгрузка оборотов", "group": "Отчёты", "description": "Исторические обороты акций и облигаций с Excel-экспортом."},
    {"id": "market-statistics", "name": "Статистика рынка", "group": "Рынок", "description": "История объёмов торгов и количества сделок."},
    {"id": "moex-news", "name": "Новости MOEX", "group": "Аналитика", "description": "Поиск новостей по дате и ISIN."},
    {"id": "company-analysis", "name": "AI-анализ компании", "group": "Аналитика", "description": "Новости, инвестиционный сигнал и фундаментальные факторы."},
    {"id": "emission-documents", "name": "Эмиссионные документы", "group": "Аналитика", "description": "PDF/DOCX, OCR и анализ условий выпуска и рисков."},
]

@app.get("/api/v1/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "bond-date-api",
        "version": app.version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

@app.get("/api/v1/modules")
def list_modules() -> dict:
    return {"items": MODULES, "count": len(MODULES)}


# In production, the same FastAPI process serves the built React application.
# During local development Vite runs separately and web/dist may not exist.
WEB_DIST = Path(__file__).resolve().parents[1] / "web" / "dist"
if WEB_DIST.is_dir():
    assets_dir = WEB_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="web-assets")

    @app.get("/", include_in_schema=False)
    def web_root():
        return FileResponse(WEB_DIST / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    def web_spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        requested = (WEB_DIST / full_path).resolve()
        if requested.is_relative_to(WEB_DIST.resolve()) and requested.is_file():
            return FileResponse(requested)
        return FileResponse(WEB_DIST / "index.html")
