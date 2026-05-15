"""
Tests for scorer.py — rule-based logic only.
nlp=None makes semantic_score return 50.0 (fallback), so no model needed.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import pytest
from scorer import Scorer
from resume_parser import ParsedResume
from jd_parser import JDParser


@pytest.fixture
def scorer():
    return Scorer(nlp=None)   # no spaCy model needed


@pytest.fixture
def spec():
    # Required and Preferred on separate lines so parser classifies them correctly
    return JDParser().parse(
        "Required\npython\npytorch\nPreferred\ndocker\n3-5 years. Bachelor required.",
        title="ML Engineer",
    )


@pytest.fixture
def strong_resume():
    r = ParsedResume()
    r.skills            = ["python", "pytorch", "docker"]
    r.experience_years  = 4.0
    r.highest_education = "bachelor"
    r.raw_text          = "Experienced ML engineer with python pytorch docker skills."
    return r


@pytest.fixture
def weak_resume():
    r = ParsedResume()
    r.skills            = []
    r.experience_years  = 0.5
    r.highest_education = None
    r.raw_text          = "Recent graduate looking for first role."
    return r


# ── ScoreBreakdown fields ──────────────────────────────────────────────────────

def test_score_returns_breakdown(scorer, strong_resume, spec):
    bd = scorer.score(strong_resume, spec)
    assert 0 <= bd.overall <= 100
    assert bd.verdict in ("SHORTLISTED", "REVIEW", "REJECTED")


def test_strong_resume_shortlisted(scorer, strong_resume, spec):
    bd = scorer.score(strong_resume, spec)
    assert bd.verdict == "SHORTLISTED"


def test_weak_resume_rejected(scorer, weak_resume, spec):
    bd = scorer.score(weak_resume, spec)
    assert bd.verdict in ("REJECTED", "REVIEW")


def test_matched_required_populated(scorer, strong_resume, spec):
    bd = scorer.score(strong_resume, spec)
    assert "python" in bd.matched_required
    assert "pytorch" in bd.matched_required


def test_matched_preferred_populated(scorer, strong_resume, spec):
    bd = scorer.score(strong_resume, spec)
    assert "docker" in bd.matched_preferred


def test_missing_required_empty_when_all_matched(scorer, strong_resume, spec):
    bd = scorer.score(strong_resume, spec)
    assert bd.missing_required == []


# ── Individual dimension scores ───────────────────────────────────────────────

def test_experience_score_in_range(scorer, strong_resume, spec):
    score = scorer._experience_score(strong_resume, spec)
    assert score == 100.0   # 4 yrs inside [3, 5]


def test_experience_score_under(scorer, weak_resume, spec):
    score = scorer._experience_score(weak_resume, spec)
    assert score < 100.0


def test_education_score_matches(scorer, strong_resume, spec):
    score = scorer._education_score(strong_resume, spec)
    assert score == 100.0   # bachelor == required


def test_education_score_missing(scorer, weak_resume, spec):
    score = scorer._education_score(weak_resume, spec)
    assert score < 100.0


def test_semantic_score_fallback_without_nlp(scorer, strong_resume, spec):
    score = scorer._semantic_score(strong_resume, spec)
    assert score == 50.0    # nlp=None → fallback
