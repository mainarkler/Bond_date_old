# Streamlit → React / FastAPI migration

Target: replace every Streamlit screen with a React + TypeScript web UI and a FastAPI backend. Existing Python calculation and data-access modules are reused where they are independent of Streamlit. The existing PostgreSQL schema and data are not redesigned.

## Non-negotiable migration rules

- Preserve the existing calculation methodology, source endpoints, filters, date semantics, export formats, and user-visible outputs.
- Do not delete or rewrite the legacy Streamlit entry point until each scenario has a replacement and a regression check.
- Do not replace live market data with fixtures or hard-coded sample values.
- Keep PostgreSQL schema and existing data intact; move only the UI-facing queries into a backend service when the issuer panel is migrated.
- Run the new site alongside the legacy app during verification. Switch the Render entry point only after the acceptance checklist passes.

## Feature inventory

| Existing section | Existing implementation | Migration status |
|---|---|---|
| РЕПО-претрейд | `app.py`: ISIN validation, security lookup, bond data and schedule | Not yet extracted into a standalone service |
| Bonds Market Change | `services/bonds_market_change.py` | FastAPI endpoint added |
| Календарь выплат | `app.py`: `get_bond_schedule`, portfolio upload and calendar report | Not yet extracted |
| Портфель по ISIN | `app.py`: portfolio resolution, FX conversion, duration and Excel report | Not yet extracted |
| Вариационная маржа | `services/vm_api_service.py` | FastAPI quote endpoint added |
| Sell Stress | `sell_stress.py`, `sell_stress_ui/service.py`, `sell_stress_ui/data.py` | Share calculation endpoint added; bond and batch/report flows remain |
| Состав индексов | `sell_stress_ui/data.py`, `index_analytics.py` | Historical ISIN membership endpoint added; complete matrix/export UI remains |
| MOEX turnover | `services/moex_turnover.py` | Aggregate turnover endpoint added |
| Выгрузка оборотов | `app.py`: turnover components and report/export UI | Not yet extracted |
| Статистика рынка | `app.py`: market history, charts and XLSX/CSV | Not yet extracted |
| Новости MOEX | `services/news_service.py` | Latest/date/ISIN endpoints added |
| AI-анализ компании | `services/company_news_analysis.py`, `signal_service.py`, `fundamental_engine.py` | Analysis, signal and fundamental endpoints added |
| Эмиссионные документы | `services/emission_documents.py` | PDF/DOCX upload, OCR, analysis and PDF report endpoint added |
| Эмитенты облигаций | `api/streamlit_app.py`: PostgreSQL market view | Not yet extracted; DB schema and data are to remain unchanged |

## Current branch foundation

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

1. Every row in the feature inventory has a replacement screen and API contract.
2. Upload flows, validation messages, progress/error states, and every CSV/XLSX/PDF/EML export are checked against the legacy behavior.
3. PostgreSQL issuer search and sorting return the same data without changing the existing schema.
4. Regression tests cover the original calculation functions and representative market-data responses.
5. The frontend production build and backend tests pass in CI.
6. Render starts the React build and FastAPI server; no Streamlit process or dependency is required.
7. Only then remove Streamlit-specific entry points, decorators, and dependencies.
