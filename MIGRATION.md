# Streamlit → React / FastAPI migration

Target: replace every Streamlit screen with a React + TypeScript web UI and a FastAPI backend. Existing Python calculation and data-access modules are reused where they are independent of Streamlit. The existing PostgreSQL schema and data are not redesigned.

## Non-negotiable migration rules

- Preserve the existing calculation methodology, source endpoints, filters, date semantics, export formats, and user-visible outputs.
- Do not delete or rewrite the legacy Streamlit entry point until each scenario has a replacement and a regression check.
- Do not replace live market data with fixtures or hard-coded sample values.
- Keep PostgreSQL schema, data and existing connection code intact. The separate PostgreSQL-dependent issuer panel is outside this migration, as previously requested.
- Run the new site alongside the legacy app during verification. Switch the Render entry point only after the acceptance checklist passes.

## Feature inventory

| Existing section | Existing implementation | Migration status |
|---|---|---|
| РЕПО-претрейд | `app.py`: ISIN validation, security lookup, bond data and schedule | Core data helpers extracted; FastAPI check endpoint added |
| Bonds Market Change | `services/bonds_market_change.py` | FastAPI endpoint added |
| Календарь выплат | `app.py`: `get_bond_schedule`, portfolio input and calendar report | Schedule API endpoint added; export/presentation still pending |
| Портфель по ISIN | `app.py`: portfolio resolution, FX conversion, duration and Excel report | Core calculation and Excel/CSV API exports added; email draft still pending |
| Вариационная маржа | `services/vm_api_service.py` | FastAPI quote endpoint added |
| Sell Stress | `sell_stress.py`, `sell_stress_ui/service.py`, `sell_stress_ui/data.py` | Share calculation endpoint added; bond and batch/report flows remain |
| Состав индексов | `sell_stress_ui/data.py`, `index_analytics.py` | Historical ISIN endpoint now returns detail + per-ISIN summary + 2-sheet Excel; matrix endpoint supports one date, range, or explicit dates; UI displays summaries and partial-failure warnings. Current membership lookup and full parity still need regression checks |
| MOEX turnover | `services/moex_turnover.py` | Aggregate turnover endpoint added |
| Выгрузка оборотов | `app.py`: turnover components and report/export UI | Multi-instrument API, REGULAR/SPEQ/NDM filters, ADTV/MDTV calculations, Excel and CSV exports; UI now exposes separate liquidity-statistics CSV |
| Статистика рынка | `app.py`: market history, charts and XLSX/CSV | History API and XLSX/CSV exports added; charts pending |
| Новости MOEX | `services/news_service.py` | Latest/date/ISIN endpoints added |
| AI-анализ компании | `services/company_news_analysis.py`, `signal_service.py`, `fundamental_engine.py` | Analysis, signal and fundamental endpoints added |
| Эмиссионные документы | `services/emission_documents.py` | PDF/DOCX upload, OCR, analysis and PDF report endpoint added |
| Отдельная панель эмитентов | `api/streamlit_app.py`: PostgreSQL market view | Out of scope per earlier instruction; existing PostgreSQL panel/code remains untouched |

## Recent hardening (2026-12-24)\n\n- Removed duplicate `/market-statistics` and `/turnover-export` route registrations.\n- Corrected `IndexAnalyticsRequest` so it models the three legacy date-selection modes without duplicate/conflicting fields.\n- Extended historical ISIN membership responses with a per-ISIN summary, invalid-input reporting, partial-index failure metadata, and a two-sheet Excel export.\n- Added regression tests for unique route registration and index date modes.\n- Extended the React results view to display index summaries and partial-data warnings.\n- Latest observed GitHub Actions run: frontend build passed; backend imports passed; 8 of 9 API tests passed. The sole failure was in the new route-uniqueness test, which inspected the mounted FastAPI app rather than its source router. The test was corrected to inspect the router directly; the corrected revision has not yet produced a verified CI result.\n\n## Current branch foundation

- `web/`: React 18, TypeScript, Vite, responsive dark financial workspace.
- `backend/main.py`: FastAPI application and API catalogue.
- `backend/routes.py`: first API adapters around existing Python services.
- `tests/test_web_api.py`: basic health and module-catalogue checks.

## Local development

Backend:

```bash
python -m pip install -r requirements-codespaces.txt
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
