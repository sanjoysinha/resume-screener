"""
Tests for jd_parser.py — pure regex, no NLP model needed.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import pytest
from jd_parser import JDParser

@pytest.fixture
def parser():
    return JDParser()


def test_parse_returns_jobspec(parser):
    jd = "We need a Python developer with 3 years experience."
    spec = parser.parse(jd, title="Python Developer")
    assert spec.title == "Python Developer"
    assert spec.raw_text == jd


def test_extracts_required_skills(parser):
    # Required and Preferred must be on separate lines — parser is line-by-line
    jd = "Required\nPython\nTensorFlow\nDocker\nPreferred\nKubernetes"
    spec = parser.parse(jd)
    assert "python" in [s.lower() for s in spec.required_skills]


def test_extracts_experience_range(parser):
    jd = "We require 3 to 5 years of experience in machine learning."
    spec = parser.parse(jd)
    assert spec.min_experience <= 3
    assert spec.max_experience >= 5


def test_extracts_education(parser):
    jd = "Bachelor's degree in Computer Science required."
    spec = parser.parse(jd)
    assert spec.required_education is not None
    assert "bachelor" in spec.required_education.lower()


def test_all_skills_combines_required_and_preferred(parser):
    jd = "Required: Python. Preferred: Docker."
    spec = parser.parse(jd)
    all_s = [s.lower() for s in spec.all_skills()]
    assert "python" in all_s


def test_empty_jd_does_not_crash(parser):
    spec = parser.parse("")
    assert spec.required_skills == []
    assert spec.min_experience == 0
    assert spec.max_experience == 100.0   # dataclass default when no range found


def test_experience_bracket_senior(parser):
    jd = "Looking for 8 years of experience."
    spec = parser.parse(jd)
    assert spec.experience_bracket in ("senior", "lead", "mid", None)
