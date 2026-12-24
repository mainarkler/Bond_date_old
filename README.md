# Bond Date — React / FastAPI migration preview

The migration branch `migration/react-fastapi` contains the new Streamlit-free website runtime:
- React + TypeScript frontend in `web/`
- FastAPI backend in `backend/`
- Production image: `Dockerfile.web`
- Production dependencies: `requirements-web.txt` (Streamlit is excluded)
- Render Blueprint in this branch deploys the new React + FastAPI container and checks `/api/v1/health`.

## Preview this branch on Render

1. In Render choose **New → Blueprint**.
2. Connect `mainarkler/Bond_date_old`.
3. Select branch `migration/react-fastapi` (do not select `main` for the migration preview).
4. Apply the Blueprint and wait for the Docker build.
5. Open the Render URL. The React site and API are served from one process; API docs are at `/api/docs`.

The production branch `main` remains unchanged and continues to use the legacy Streamlit deployment until the migration acceptance checks are complete. PostgreSQL schema, data and existing connection code are not modified by this migration.

## Render environment variables

For remote AI analysis (company signals and full emission-document analysis), configure these in the Render service environment:
- `OPENAI_API_KEY` — API key for the remote AI provider.
- `OPENAI_MODEL` — optional model override (default `gpt-4o-mini`).
- `OPENAI_BASE_URL` — optional OpenAI-compatible API base URL.
- `NEWSAPI_KEY` and `GNEWS_KEY` — optional additional news providers.
- `REDIS_URL` — optional shared cache; the app falls back to local in-process caching if unset.
- `EMISSION_OCR_LANG` — optional Tesseract language list (default `rus+eng`).

The web image intentionally omits the native `llama.cpp` package. If `OPENAI_API_KEY` is not set, OCR and keyword extraction remain available, but full LLM document analysis cannot run on the Render image using the legacy local GGUF model.

---

## Local development

Backend: `python -m pip install -r requirements-web.txt && uvicorn backend.main:app --reload --port 8000`

Frontend in a second terminal: `cd web && npm install && npm run dev`

Set `VITE_API_BASE_URL=http://localhost:8000` in `web/.env.local` when running the frontend separately.

See [MIGRATION.md](MIGRATION.md) for the feature inventory and release gate.

---

## Облачный запуск на Render

Основное приложение запускается из корневого файла `app.py` через Docker. PostgreSQL-функциональность и существующий код подключения к базе данных не изменяются.

### Первое развёртывание

1. Откройте [Render](https://render.com/) и войдите через GitHub.
2. В панели Render выберите **New → Blueprint**.
3. Подключите репозиторий `mainarkler/Bond_date_old` и выберите ветку `main`.
4. Render обнаружит `render.yaml`. Нажмите **Apply** и дождитесь сборки Docker-образа и запуска сервиса.
5. Откройте выданный Render адрес вида `https://bond-date-old.onrender.com`.

Конфигурация использует Dockerfile, Python 3.11 и системный пакет Tesseract OCR. Python-зависимости устанавливаются из `requirements-codespaces.txt`; `llama-cpp-python` намеренно не устанавливается, так как это необязательная локальная LLM-функция и её сборка заметно увеличивает время деплоя.

### PostgreSQL и переменные окружения

Если отдельным разделам приложения нужна PostgreSQL, добавьте в Render в **Environment** те же переменные окружения, которые используются в текущем рабочем окружении проекта. Значения секретов не следует записывать в GitHub или Dockerfile. Само подключение к PostgreSQL в коде не переносилось и не переписывалось.

### Ограничения бесплатного тарифа

На бесплатном тарифе Render веб-сервис может засыпать после периода бездействия; первый запрос после сна будет медленнее. Локальная файловая система бесплатного сервиса не предназначена для постоянного хранения загруженных пользователями файлов.

# Bond_date_old

## Запуск в GitHub Codespaces

Репозиторий подготовлен для запуска основного приложения `app.py` в браузере через GitHub Codespaces. PostgreSQL-функциональность не переносится и не изменяется; для разделов, которым нужна база данных, по-прежнему требуется доступная PostgreSQL и соответствующие переменные окружения.

1. Откройте репозиторий и нажмите **Code → Codespaces → Create codespace on main**.
2. При первом создании Codespace автоматически установит Python-зависимости и системный пакет Tesseract OCR.
3. Streamlit запустится автоматически на порту **8501**; Codespaces откроет приложение в браузере. Если вкладка не открылась, откройте вкладку **Ports** и перейдите по forwarded port **8501**.
4. Для повторного запуска в терминале Codespaces выполните:

   ```bash
   python -m streamlit run app.py --server.address=0.0.0.0 --server.port=8501
   ```

В Codespaces используется отдельный файл `requirements-codespaces.txt`. Пакет `llama-cpp-python` не устанавливается при первом запуске, поскольку он нужен только для отдельной функции локального LLM-анализа документов и может требовать длительной установки/сборки. Остальные зависимости приложения устанавливаются автоматически.

Codespaces — среда разработки/запуска, а не постоянный публичный хостинг: доступность приложения зависит от состояния Codespace. GitHub Pages и GitHub Actions не заменяют постоянно работающий сервер Streamlit.

## API

### Variation margin (VM)

The Streamlit application currently exposes the PDF report through a query-string action:

```text
GET https://bonddate.streamlit.app/?action=vm_pdf&trade_name=gold-12.26&quantity=3000
```

- `trade_name` — futures contract name or ticker, for example `gold-12.26`.
- `quantity` — number of contracts in the position.
- Response — PDF report (not JSON).

#### Planned JSON endpoints

The following URLs describe the intended JSON API contract. **They are not available on `bonddate.streamlit.app` yet**; the corresponding request handlers must be implemented and deployed before clients can use them.

| Method | Full URL example | Intended response |
|---|---|---|
| Full quote and VM data | `GET /api/v1/vm?trade_name=gold-12.26&quantity=3000` | Contract ID, quote time, BID, previous price, price change, VM per contract, position VM |
| VM per contract | `GET /api/v1/vm/variation-margin?trade_name=gold-12.26` | VM per contract in RUB |
| Quote timestamp | `GET /api/v1/vm/quote-time?trade_name=gold-12.26` | Quote time and trade date |
| Contract price change | `GET /api/v1/vm/price-change?trade_name=gold-12.26` | Current BID, previous price, price change percentage |
| Position VM | `GET /api/v1/vm/position-margin?trade_name=gold-12.26&quantity=3000` | VM per contract, quantity, total position VM |

When deployed as a separate API service, the full URLs will have the form:

```text
https://<api-host>/api/v1/vm?trade_name=gold-12.26&quantity=3000
https://<api-host>/api/v1/vm/variation-margin?trade_name=gold-12.26
https://<api-host>/api/v1/vm/quote-time?trade_name=gold-12.26
https://<api-host>/api/v1/vm/price-change?trade_name=gold-12.26
https://<api-host>/api/v1/vm/position-margin?trade_name=gold-12.26&quantity=3000
```

The JSON API should return `Content-Type: application/json`. If token authentication is enabled, send the token in the `X-API-Token` request header.

#### Data definitions

- `quote_time` — update time reported by MOEX ISS.
- `variation_margin_per_contract_rub` — calculated using the current `BID`, previous `PREVPRICE`, and contract tick-price multiplier.
- `price_change_pct` — percentage change field reported by MOEX ISS (`LASTTOPREVPRICE`).
- `position_variation_margin_rub` — VM per contract multiplied by `quantity`. This is the calculated variation margin for the position, not exchange initial margin / collateral.

Example JSON response shape (values are illustrative, not live quotes):

```json
{
  "trade_name": "gold-12.26",
  "secid": "GOLD-12.26",
  "quantity": 3000,
  "quote_time": "2026-10-22 15:45:00",
  "bid": 0,
  "previous_price": 0,
  "price_change_pct": 0,
  "variation_margin_per_contract_rub": 0,
  "position_variation_margin_rub": 0,
  "source": "MOEX ISS"
}
```

## News + Fundamental Engine

### New modules

```text
services/
  query_expander.py
news/
  fetcher.py
services/
  company_news_analysis.py
  signal_service.py
  fundamental_engine.py
api/
  company_news_api.py
```

### News status field

All analysis/signal/fundamental pipelines now propagate:

```json
{ "news_status": "ok | empty | error" }
```

### Example

```json
{
  "query": "AAPL",
  "expanded_queries": ["AAPL", "Apple", "Apple Inc"],
  "news_status": "ok",
  "news_count": 42
}
```

## Sell Stress Share batch web-report

The Share batch mode in `🧩 Sell_stres` can export an interactive web report (`.html`) with filtering/grouping.

### What is included

- UI/business/data separation:
  - UI integration in existing app: `app.py` (`🧩 Sell_stres` / `Share`)
  - Filters/data loading from MOEX index analytics API: `sell_stress_ui/data.py`
  - HTML report export builder: `sell_stress_ui/reporting.py`

### Run

```bash
streamlit run app.py
```

### Test/check

```bash
python -m compileall app.py sell_stress_ui
```

### Notes

- Asset list can be filtered by index (`IMOEX`, `RTS`) and stock text filter.
- Repeated calculations are cached in `sell_stress_ui/service.py` with `lru_cache`.
- Results can be exported as CSV from the UI.
- In Share batch mode, an additional interactive HTML report export is available (2 sheets/tabs).
- Sheet 1 contains the chart with vertical axis `DeltaP` and horizontal axis `Q`.
- HTML report includes filters by index, ticker, and ISIN.
- Batch report ranks ISINs by index inclusion across the full MOEX stock-index catalog (main/sector/thematic), using MOEX index analytics endpoint and ticker -> ISIN resolution via `.../markets/shares/securities/{ticker}`.

## ISIN lookup across MOEX stock indices

The `🧾 Состав индекса` view includes a separate ISIN search. It resolves the
security through MOEX ISS, checks the current composition of the configured
main, sector and thematic stock-index catalog, and shows every matching index
with its code and security weight. The result can be exported to CSV.

## MOEX ISS TLS / SSL configuration

All Requests-based calls to `https://iss.moex.com` are covered centrally by
`sitecustomize.py`, including index analytics, securities, bonds, turnover,
FORTS, history and news. No individual loader needs to pass a TLS flag.

For compatibility with networks that inject a self-signed certificate,
`MOEX_SSL_VERIFY` defaults to `false` for the `iss.moex.com` host only.
This disables server-certificate verification and is an insecure temporary
workaround: use it only on a trusted network. To restore normal TLS validation,
set:

```text
MOEX_SSL_VERIFY=true
```

When certificate verification is enabled and the runtime is behind a corporate
HTTPS-inspection proxy, obtain its root CA in PEM format from the network
administrator and configure:

```text
MOEX_CA_BUNDLE=/absolute/path/to/corporate-root-ca.pem
MOEX_SSL_VERIFY=true
```

The private CA is appended to certifi's public CA bundle. Restart the Streamlit
process after changing environment variables. Never use this workaround for
hosts other than MOEX ISS.


## Historical index membership export by ISIN

The `🧾 Состав индекса` view includes a separate historical batch export:
enter multiple ISINs and select a date to retrieve their membership across
the configured MOEX stock-index catalog. The UI displays a detailed
ISIN/index table and an aggregate row for every submitted ISIN, including
securities with no matches. Excel export contains two worksheets:
`Состав индексов` and `Сводка по ISIN`.

When a composition is unavailable on the requested calendar date, the loader
checks up to 14 preceding calendar days and includes the snapshot date used
for each index in the output. Failed index/security lookups are reported so
partial results are not mistaken for a complete scan.
