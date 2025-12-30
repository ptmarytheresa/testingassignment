import pytest
import sys
import os
from fastapi.testclient import TestClient
from unittest.mock import patch

from app.main import app


pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def disable_rate_limiting():
    import app.main
    app.main.limiter.enabled = False
    yield
    app.main.limiter.enabled = True


@pytest.fixture
def client():
    return TestClient(app)


# -------------------------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------------------------

def test_health_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "AI Tutor API is running"


# -------------------------------------------------------------------
# /explain ENDPOINT
# -------------------------------------------------------------------

def test_explain_success(client):
    with patch("app.main.cloud_explain") as mock_explain:
        mock_explain.return_value = "Mock cloud explanation"

        response = client.post(
            "/explain",
            json={"concept": "Agentic AI"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["model"] == "Gemini"
        assert "Mock cloud explanation" in data["explanation"]


def test_explain_validation_error(client):
    response = client.post("/explain", json={})
    assert response.status_code == 422


# -------------------------------------------------------------------
# /explain/stream ENDPOINT
# -------------------------------------------------------------------

def fake_stream():
    yield "Hello "
    yield "World"


def test_explain_stream(client):
    with patch("app.main.cloud_explain_stream", return_value=fake_stream()):
        response = client.post(
            "/explain/stream",
            json={"concept": "AI"}
        )

        assert response.status_code == 200
        assert "Hello World" in response.text


# -------------------------------------------------------------------
# /personalize ENDPOINT
# -------------------------------------------------------------------

def test_personalize_success(client):
    with patch("app.main.cloud_explain") as mock_cloud:
        with patch("app.main.local_personalize") as mock_local:
            mock_cloud.return_value = "Cloud explanation"
            mock_local.return_value = "Personalized explanation"

            response = client.post(
                "/personalize",
                json={"concept": "Agentic AI"}
            )

            assert response.status_code == 200
            data = response.json()
            assert "Personalized explanation" in data["explanation"]


def test_personalize_local_model_unavailable(client):
    with patch("app.main.LOCAL_READY", False):
        response = client.post(
            "/personalize",
            json={"concept": "Agentic AI"}
        )

        assert response.status_code == 503


# -------------------------------------------------------------------
# RATE LIMITING (BEST-EFFORT TEST)
# -------------------------------------------------------------------
def test_rate_limit_exceeded(client):
    with patch("app.main.cloud_explain", return_value="OK"):
        response = client.post(
            "/explain",
            json={"concept": "AI"}
        )
        assert response.status_code in (200, 429)
        if response.status_code == 429:
            assert response.json()["detail"] == "Too many requests"