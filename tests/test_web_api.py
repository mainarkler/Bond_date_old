from fastapi.testclient import TestClient

from backend.main import app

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
    assert payload["count"] == 14
    assert {"repo", "portfolio", "variation-margin", "sell-stress", "emission-documents"} <= ids
