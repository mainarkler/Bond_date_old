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
    assert "/api/v1/calendar" in paths
    assert "/api/v1/portfolio/report" in paths
    assert "/api/v1/market-statistics" in paths
    assert "/api/v1/turnover-export" in paths
    assert "/api/v1/emission-documents/analyze" in paths
    assert "/api/v1/sell-stress/calculate" in paths
    assert "/api/v1/index-analytics/matrix" in paths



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
