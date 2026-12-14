"""Offline tests for the read-only FastAPI risk monitor, CORS, and fixture serving."""

from __future__ import annotations

from fastapi.testclient import TestClient

from caldera.config import ALLOWED_CORS_ORIGINS
from caldera.web.app import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert "latest_snapshot_utc" in body


def test_summary_endpoint() -> None:
    resp = client.get("/api/summary")
    assert resp.status_code == 200
    body = resp.json()
    for key in (
        "latest_snapshot_utc",
        "trtm_60d_vol_pct",
        "equal_weight_60d_vol_pct",
        "screened_crash_count",
        "selected_alpha_cv",
        "condition_number",
        "estimators",
    ):
        assert key in body
    assert isinstance(body["estimators"], list)
    assert len(body["estimators"]) >= 5


def test_outlyingness_endpoint_and_limit_guard() -> None:
    resp = client.get("/api/outlyingness?limit=90")
    assert resp.status_code == 200
    body = resp.json()
    assert body["limit"] == 90
    assert 1 <= len(body["days"]) <= 90
    first = body["days"][0]
    assert set(first.keys()) == {"date", "outlyingness", "trimmed"}

    # Enforce DoS protection bound limit <= 365
    bad = client.get("/api/outlyingness?limit=366")
    assert bad.status_code == 422


def test_rolling_and_dashboard_html() -> None:
    resp = client.get("/api/rolling")
    assert resp.status_code == 200
    body = resp.json()
    assert "dates" in body and "series" in body
    assert "TRTM" in body["series"]
    assert len(body["dates"]) == len(body["series"]["TRTM"])

    page = client.get("/")
    assert page.status_code == 200
    assert "caldera" in page.text


def test_cors_and_read_only_enforcement() -> None:
    origin = ALLOWED_CORS_ORIGINS[0]
    resp = client.get("/api/summary", headers={"Origin": origin})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == origin
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"

    post_resp = client.post("/api/summary", json={})
    assert post_resp.status_code == 405
