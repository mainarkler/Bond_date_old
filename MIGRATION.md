# Streamlit → React / FastAPI migration

Target: replace every Streamlit screen with a React + TypeScript web UI and a FastAPI backend. Existing Python calculation and data-access modules are reused where they are independent of Streamlit. The existing PostgreSQL schema and data are not redesigned.

## Non-negotiable migration rules

- Preserve the existing calculation methodology, source endpoints, filters, date semantics, export formats, and user-visible outputs.
- Do not delete or rewrite the legacy Streamlit entry point until each scenario has a replacement and a regression check.
- Do not replace live market data with fixtures or hard-coded sample values.
- Keep PostgreSQL schema, data and existing connection code intact. The separate PostgreSQL-dependent issuer panel remains outside the React migration and runs as its own service.
- Run the new site alongside the legacy app during verification. Switch the Render entry point only after the acceptance checklist passes.

## Feature inventory

| Existing section | Existing implementation | Migration status |
|---|---|---|
| РЕПО-претрейд | `app.py`: ISIN validation, security lookup, bond data, issuer mapping, overnight / extra-day cutoff | CSV/XLS/XLSX upload, manual ISIN input, issuer mapping, overnight / extra-day settings, cutoff-only filter and XLSX/CSV exports |
| Bonds Market Change | `services/bonds_market_change.py` | FastAPI endpoint with legacy display columns and XLSX/CSV exports |
| Календарь выплат | `app.py`: `get_bond_schedule`, portfolio input and calendar report | Future coupon / put / call / maturity cash-flow matrix with XLSX/CSV exports |
| Портфель по ISIN | `app.py`: portfolio resolution, FX conversion, duration, issuer/currency/type composition and Excel report | Calculation, details, composition tables, XLSX/CSV exports and reusable email draft / EML composer |
| Вариационная маржа | `services/vm_api_service.py`, VM / gold / XAUUSD helpers from `app.py` | MOEX VM, USD/RUB, gold VaR, XAUUSD news, daily/intraday charts, PDF/XLSX/CSV report and email draft attachment |
| Sell Stress | `sell_stress.py`, `sell_stress_ui/service.py`, `sell_stress_ui/data.py`, `sell_stress_ui/reporting.py` | Share and bond batch APIs; per-security Q; all-index share universe; free-float prefetch; ΔP/meta exports and share HTML report |
| Состав индексов | `sell_stress_ui/data.py`, `index_analytics.py` | Historical ISIN lookup plus full historical weight matrix by date range / explicit snapshots, with XLSX export |
| MOEX turnover | `services/moex_turnover.py` | Multi-instrument portfolio dashboard, REGULAR/SPEQ/NDM split, index grouping, daily totals and multi-sheet Excel dashboard |
| Выгрузка оборотов | `app.py`: turnover components and report/export UI | Multi-instrument API, REGULAR/SPEQ/NDM filters, ADTV/MDTV calculations, Excel and CSV exports; UI now exposes separate liquidity-statistics CSV |
| Статистика рынка | `app.py`: market history, charts and XLSX/CSV | Per-instrument history, daily turnover / trades charts, metrics, XLSX/CSV exports |
| Новости MOEX | `services/news_service.py` | Latest/date/ISIN endpoints added |
| AI-анализ компании | `services/keyword_news_block.py`, `services/company_news_analysis.py`, `signal_service.py`, `fundamental_engine.py` | Original keyword news pool, depth window, multi-variant summary, signal and fundamental endpoints |
| Эмиссионные документы | `services/emission_documents.py` | PDF/DOCX upload, OCR, keyword extraction, AI analysis and PDF report endpoint; the UI exposes the single-run workflow |
| Отдельная панель эмитентов | `api/streamlit_app.py`: PostgreSQL market view | Out of scope per earlier instruction; existing PostgreSQL panel/code remains untouched |

## Recent migration work (2026-12-24)

- Extracted the bond, portfolio, historical-index, and Sell Stress calculation paths into Streamlit-independent services.
- Added batch Sell Stress for shares and bonds, per-instrument Q, all-index share runs, free-float prefetch, metadata exports and HTML report output.
- Added coupon calendar cash-flow matrix, multi-instrument MOEX turnover dashboard, optional ADTV/MDTV calculations, and additional CSV/XLSX exports.
- Added the original keyword-based Russian news aggregation workflow with configurable depth and summary variants.
- Restored the REPO upload / duration / cutoff workflow and the full VM report path, including gold VaR, XAUUSD news, charts and PDF/XLSX/CSV output.
- Added a reusable email draft composer with EML attachments for generated reports.
- Restored bounded TTL caching for MOEX/bond/portfolio data and index snapshots.
- Added OpenAI-compatible remote document analysis so Render does not need the native local GGUF/llama.cpp runtime.
- Added `requirements-web.txt`, which excludes Streamlit, and a production `Dockerfile.web` that builds React and serves it from FastAPI.
- Added a separate `Dockerfile.issuer-panel` and Render service for `api/streamlit_app.py`; its PostgreSQL connection code and query logic are unchanged.
- Kept the primary `Dockerfile.web` free of Streamlit and the issuer-panel entry point, even though the shared Docker build context makes those files available to the isolated panel image.
- Added explicit Render environment-variable declarations for `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER` and `DB_PASSWORD`; the deployment owner must populate them with the existing PostgreSQL connection settings.

## Current branch foundation

- `web/`: React 18, TypeScript, Vite, responsive dark financial workspace.
- `backend/main.py`: FastAPI application and API catalogue.
- `backend/routes.py`: API adapters around the extracted Python analytics services.
- `requirements-web.txt` and `Dockerfile.web`: primary production runtime without Streamlit. `Dockerfile.issuer-panel` separately installs `requirements-codespaces.txt` and starts the PostgreSQL issuer panel.
- `tests/test_web_api.py`: health, API catalogue, route contracts, REPO cutoff behavior and VM PDF/VaR smoke checks.

## Local development

Backend:

```bash
python -m pip install -r requirements-web.txt
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Frontend (separate terminal):

```bash
cd web
npm install
npm run dev
```

Set `VITE_API_BASE_URL=http://localhost:8000` in `web/.env.local` when running the frontend separately from the API.

API docs: `http://localhost:8000/api/docs`.

## Release gate before retiring Streamlit

1. Every in-scope feature has a replacement screen and API contract.
2. Upload flows, validation messages, progress/error states, and every CSV/XLSX/PDF/EML export are checked against the legacy behavior.
3. Existing PostgreSQL integration files and schema remain unchanged.
4. Regression tests cover the original calculation functions and representative market-data responses.
5. The frontend production build and backend tests pass in CI.
6. Render starts the React build and FastAPI server; no Streamlit process or dependency is required.
7. Only then remove Streamlit-specific entry points, decorators, and dependencies.
