"""Tests for the FastAPI web layer. They are skipped if FastAPI is not installed."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import create_app  # noqa: E402
from src.api.schemas import EXAMPLE_SESSION  # noqa: E402


@pytest.fixture(scope="module")
def client(api_scorer):
    with TestClient(create_app(api_scorer)) as c:  # `with` runs the startup code
        yield c


def test_health(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model"] == "Random Forest" and body["threshold"] == 0.2


def test_model_info(client) -> None:
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json()["uses_page_values"] is False


def test_predict_one_session(client) -> None:
    r = client.post("/predict", json=EXAMPLE_SESSION)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["purchase_probability"] <= 1.0
    assert body["flagged"] == (body["purchase_probability"] >= body["threshold"])
    assert len(body["reasons"]) == 5
    assert body["model"] == "Random Forest" and body["explanation_unit"] == "probability"


def test_predict_without_explanation_and_with_top_k(client) -> None:
    plain = client.post("/predict?explain=false", json=EXAMPLE_SESSION).json()
    assert plain["reasons"] is None
    short = client.post("/predict?top_k=2", json=EXAMPLE_SESSION).json()
    assert len(short["reasons"]) == 2


def test_predict_is_repeatable(client) -> None:
    a = client.post("/predict", json=EXAMPLE_SESSION).json()
    b = client.post("/predict", json=EXAMPLE_SESSION).json()
    assert a == b


@pytest.mark.parametrize(
    "change",
    [{"ExitRates": 2.0}, {"Month": "Smarch"}, {"Region": 0}, {"Weekend": "maybe"}],
)
def test_invalid_session_is_refused_with_422(client, change) -> None:
    r = client.post("/predict", json={**EXAMPLE_SESSION, **change})
    assert r.status_code == 422
    assert "detail" in r.json()


def test_missing_field_is_refused_with_422(client) -> None:
    incomplete = {k: v for k, v in EXAMPLE_SESSION.items() if k != "Browser"}
    assert client.post("/predict", json=incomplete).status_code == 422


@pytest.mark.parametrize("top_k", [0, 21])
def test_top_k_out_of_range_is_refused(client, top_k) -> None:
    assert client.post(f"/predict?top_k={top_k}", json=EXAMPLE_SESSION).status_code == 422


def test_batch(client) -> None:
    sessions = [EXAMPLE_SESSION, {**EXAMPLE_SESSION, "ProductRelated": 2, "ExitRates": 0.15}]
    r = client.post("/predict/batch", json={"sessions": sessions})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2 and len(body["predictions"]) == 2
    assert all(p["reasons"] is None for p in body["predictions"])
    single = client.post("/predict?explain=false", json=EXAMPLE_SESSION).json()
    assert body["predictions"][0]["purchase_probability"] == pytest.approx(
        single["purchase_probability"], abs=1e-6
    )


def test_batch_with_explanations(client) -> None:
    r = client.post("/predict/batch?explain=true&top_k=3", json={"sessions": [EXAMPLE_SESSION]})
    assert len(r.json()["predictions"][0]["reasons"]) == 3


def test_empty_and_oversized_batches_are_refused(client) -> None:
    assert client.post("/predict/batch", json={"sessions": []}).status_code == 422
    too_many = {"sessions": [EXAMPLE_SESSION] * 501}
    assert client.post("/predict/batch", json=too_many).status_code == 422


def test_docs_and_openapi_are_served(client) -> None:
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model-info", "/predict", "/predict/batch"} <= set(paths)
