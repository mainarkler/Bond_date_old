from fastapi.testclient import TestClient

from backend.main import app
from services.bond_analytics import isin_checksum_valid, isin_format_valid
from services.sell_stress_service import calculate_sell_stress

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_module_catalog_contains_all_primary_sections():
    response = client.get("/api/v1/modules")
    assert response.status_code == 200
    payload = response.json()
    ids = {item["id"] for item in payload["items"]}
    assert payload["count"] == 13
    assert {"repo", "portfolio", "variation-margin", "sell-stress", "emission-documents"} <= ids


def test_isin_validation_is_available_without_streamlit():
    assert isin_format_valid("US0378331005")
    assert isin_checksum_valid("US0378331005")
    assert not isin_checksum_valid("US0378331004")


def test_fastapi_exposes_first_wave_of_migrated_services():
    paths = set(app.openapi()["paths"])
    assert "/api/v1/repo/check" in paths
    assert "/api/v1/repo/upload" in paths
    assert "/api/v1/vm/report" in paths
    assert "/api/v1/calendar" in paths
    assert "/api/v1/portfolio/report" in paths
    assert "/api/v1/market-statistics" in paths
    assert "/api/v1/turnover-export" in paths
    assert "/api/v1/emission-documents/analyze" in paths
    assert "/api/v1/sell-stress/calculate" in paths
    assert "/api/v1/index-analytics/matrix" in paths
    assert "/api/v1/sell-stress/batch" in paths
    assert "/api/v1/moex-turnover/portfolio" in paths
    assert "/api/v1/company-analysis/keyword" in paths



def test_sell_stress_validation_rejects_share_q_above_free_float_limit():
    import pytest

    with pytest.raises(ValueError):
        calculate_sell_stress(
            market_kind="shares", isin="US0378331005", secid="AAPL", q_max=101,
            c_value=1, date_from="2024-01-01", date_to="2024-02-01", q_mode="log",
        )


def test_sell_stress_validation_rejects_invalid_date_range():
    import pytest

    with pytest.raises(ValueError):
        calculate_sell_stress(
            market_kind="bonds", isin="", secid="SU26238RMFS4", q_max=100000,
            c_value=1, date_from="2024-02-01", date_to="2024-01-01", q_mode="linear",
        )



def test_market_statistics_and_turnover_routes_are_registered_once():
    from backend.routes import router

    route_pairs = [
        ("/api/v1/market-statistics", "GET"),
        ("/api/v1/turnover-export", "POST"),
    ]
    for path, method in route_pairs:
        matches = [
            route for route in router.routes
            if getattr(route, "path", None) == path and method in getattr(route, "methods", set())
        ]
        assert len(matches) == 1


def test_index_analytics_request_supports_legacy_date_modes():
    from backend.routes import IndexAnalyticsRequest

    one_day = IndexAnalyticsRequest(
        index_codes=["IMOEX"],
        date_from="2026-01-15",
        date_to="2026-01-15",
    )
    date_range = IndexAnalyticsRequest(
        index_codes=["IMOEX", "RTSI"],
        date_from="2026-01-01",
        date_to="2026-01-31",
    )
    explicit_dates = IndexAnalyticsRequest(
        index_codes=["IMOEX"],
        date_from="2026-01-01",
        date_to="2026-01-31",
        requested_dates=["2026-01-03", "2026-01-15", "2026-01-30"],
    )
    assert one_day.date_from == one_day.date_to
    assert date_range.index_codes == ["IMOEX", "RTSI"]
    assert len(explicit_dates.requested_dates) == 3


def test_historical_index_membership_api_exposes_detail_and_summary_export():
    paths = app.openapi()["paths"]
    assert "/api/v1/index-membership/history" in paths
    assert "post" in paths["/api/v1/index-membership/history"]



def test_repo_cutoff_filter_and_overnight_window(monkeypatch):
    from datetime import date, timedelta
    import services.repo_service as repo_service

    soon = (date.today() + timedelta(days=2)).isoformat()
    later = (date.today() + timedelta(days=10)).isoformat()
    monkeypatch.setattr(repo_service, "fetch_isins", lambda values, show_progress=False: [
        {"ISIN": "US0378331005", "Наименование инструмента": "Near", "Дата погашения": soon},
        {"ISIN": "US5949181045", "Наименование инструмента": "Far", "Дата погашения": later},
    ])
    monkeypatch.setattr(repo_service, "fetch_portfolio_p_issuer_map", lambda: {})
    report = repo_service.build_repo_report(
        ["US0378331005", "US5949181045"], overnight=False, extra_days=2, only_orange=True
    )
    assert report["all_count"] == 2
    assert report["count"] == 1
    assert report["danger_count"] == 1



def test_vm_report_pdf_builder_creates_a_pdf_without_network():
    import pandas as pd
    from services.vm_report_service import _build_pdf, calculate_var_results

    report = {
        "trade_name": "GOLD-12.26", "secid": "GOLD-12.26", "trade_date": "2026-12-24",
        "quantity": 10, "bid": 100.0, "previous_price": 99.0,
        "variation_margin_per_contract_rub": 10.0, "position_variation_margin_rub": 100.0,
        "usd_rub": 90.0, "usd_rub_date": "24.12.2026", "limit_sum": 5000.0,
    }
    var = calculate_var_results([0.01, -0.02, 0.005])
    assert var["VAR_results"]
    pdf = _build_pdf(report, pd.DataFrame([{"Дни": 1, "VaR, %": -2.0}]), [], None, None)
    assert pdf.startswith(b"%PDF")



def test_emission_document_ai_uses_remote_openai_when_configured(monkeypatch):
    import services.emission_documents as documents

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "{\\"facts\\":{},\\"analysis\\":{}}"}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(documents.requests, "post", lambda *args, **kwargs: FakeResponse())
    monkeypatch.setattr(documents, "_get_qwen", lambda **kwargs: (_ for _ in ()).throw(AssertionError("local model must not load")))
    assert documents._llm_complete("system", "user").startswith("{")
