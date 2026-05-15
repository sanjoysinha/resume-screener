"""
Tests for api.py — FastAPI endpoints.
ResumeScreener is mocked so no spaCy model is loaded during tests.
"""
import sys, pathlib, io
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

import api as api_module
from api import app


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_screener():
    """Inject a fake ResumeScreener into app.state so no model loads."""
    screener = MagicMock()
    screener.screen_batch.return_value = []
    screener.export_json.return_value  = [
        {
            "file":  "test.pdf",
            "error": None,
            "candidate": {
                "name":              "Jane Doe",
                "email":             "jane@example.com",
                "phone":             "+1 555 0001",
                "location":          "New York",
                "experience_years":  5.0,
                "highest_education": "master",
                "skills":            ["python", "pytorch"],
                "certifications":    [],
            },
            "score": {
                "overall":           75.0,
                "verdict":           "SHORTLISTED",
                "skills_score":      80.0,
                "experience_score":  90.0,
                "education_score":   100.0,
                "semantic_score":    50.0,
                "matched_required":  ["python"],
                "matched_preferred": ["pytorch"],
                "missing_required":  [],
            },
        }
    ]
    app.state.screener = screener
    yield screener


@pytest.fixture
def client():
    return TestClient(app)


def _dummy_pdf() -> bytes:
    """Minimal valid-ish file bytes for upload testing."""
    return b"%PDF-1.4 dummy resume content for testing"


# ── /health ───────────────────────────────────────────────────────────────────

def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["models_loaded"] is True


# ── /screen ───────────────────────────────────────────────────────────────────

def test_screen_returns_200(client):
    resp = client.post(
        "/screen",
        data={"jd": "Python ML engineer 3 years", "title": "ML Engineer"},
        files=[("resumes", ("test.pdf", io.BytesIO(_dummy_pdf()), "application/pdf"))],
    )
    assert resp.status_code == 200


def test_screen_response_structure(client):
    resp = client.post(
        "/screen",
        data={"jd": "Python ML engineer", "title": "ML Engineer"},
        files=[("resumes", ("test.pdf", io.BytesIO(_dummy_pdf()), "application/pdf"))],
    )
    body = resp.json()
    assert "job_title"   in body
    assert "total"       in body
    assert "shortlisted" in body
    assert "results"     in body


def test_screen_summary_counts(client):
    resp = client.post(
        "/screen",
        data={"jd": "Python ML engineer", "title": "ML Engineer"},
        files=[("resumes", ("test.pdf", io.BytesIO(_dummy_pdf()), "application/pdf"))],
    )
    body = resp.json()
    assert body["total"] == 1
    assert body["shortlisted"] == 1


def test_screen_candidate_fields(client):
    resp = client.post(
        "/screen",
        data={"jd": "Python ML engineer", "title": "ML Engineer"},
        files=[("resumes", ("test.pdf", io.BytesIO(_dummy_pdf()), "application/pdf"))],
    )
    candidate = resp.json()["results"][0]["candidate"]
    assert candidate["name"]  == "Jane Doe"
    assert candidate["email"] == "jane@example.com"


def test_screen_score_fields(client):
    resp = client.post(
        "/screen",
        data={"jd": "Python ML engineer", "title": "ML Engineer"},
        files=[("resumes", ("test.pdf", io.BytesIO(_dummy_pdf()), "application/pdf"))],
    )
    score = resp.json()["results"][0]["score"]
    assert score["verdict"] == "SHORTLISTED"
    assert score["overall"] == 75.0


def test_screen_rejects_unsupported_filetype(client):
    resp = client.post(
        "/screen",
        data={"jd": "Python ML engineer"},
        files=[("resumes", ("resume.txt", io.BytesIO(b"plain text"), "text/plain"))],
    )
    assert resp.status_code == 422


def test_screen_requires_jd(client):
    resp = client.post(
        "/screen",
        files=[("resumes", ("test.pdf", io.BytesIO(_dummy_pdf()), "application/pdf"))],
    )
    assert resp.status_code == 422
