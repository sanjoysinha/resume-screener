"""
jd_parser.py
------------
Parses a Job Description (plain text or dict) into a structured spec
that the scorer can compare against a parsed resume.
"""

import re
import json
import pathlib
from dataclasses import dataclass, field
from typing import Optional

from config import EDUCATION_LEVELS, EXPERIENCE_BRACKETS


_SKILLS_PATH = pathlib.Path(__file__).parent / "data" / "skills.json"
_SKILLS_DB: dict = json.loads(_SKILLS_PATH.read_text())

ALL_SKILLS: set[str] = set()
for _cat_skills in _SKILLS_DB.values():
    ALL_SKILLS.update(s.lower() for s in _cat_skills)

_DEGREE_RE = re.compile(
    r"\b(phd|ph\.d|doctorate|master(?:s)?|m\.s|mba|bachelor(?:s)?|b\.s|b\.e|"
    r"b\.tech|b\.sc|associate|high\s+school|diploma)\b",
    re.I,
)

_EXP_RE = re.compile(
    r"(\d+)\+?\s*(?:to|-)\s*(\d+)?\s*years?|(\d+)\+\s*years?|(\d+)\s*years?\s+of",
    re.I,
)

_REQUIRED_KW  = re.compile(r"\b(required|must\s+have|mandatory|essential)\b", re.I)
_PREFERRED_KW = re.compile(r"\b(preferred|nice\s+to\s+have|bonus|desirable|optional)\b", re.I)


@dataclass
class JobSpec:
    title:               str            = ""
    raw_text:            str            = ""
    required_skills:     list[str]      = field(default_factory=list)
    preferred_skills:    list[str]      = field(default_factory=list)
    min_experience:      float          = 0.0   # years
    max_experience:      float          = 100.0 # years
    required_education:  Optional[str]  = None  # e.g. "bachelor"
    experience_bracket:  Optional[str]  = None  # e.g. "mid"

    def all_skills(self) -> list[str]:
        return list(set(self.required_skills + self.preferred_skills))


class JDParser:
    """Parse a plain-text job description into a JobSpec."""

    def parse(self, text: str, title: str = "") -> JobSpec:
        spec = JobSpec(raw_text=text, title=title)
        spec.required_skills, spec.preferred_skills = self._extract_skills(text)
        spec.min_experience, spec.max_experience    = self._extract_experience(text)
        spec.required_education                     = self._extract_education(text)
        spec.experience_bracket                     = self._classify_bracket(spec.min_experience)
        return spec

    # ── skill extraction ──────────────────────────────────────────────────────

    @staticmethod
    def _extract_skills(text: str) -> tuple[list[str], list[str]]:
        """
        Split text around required/preferred markers, then match skills.
        Falls back to a single skill list if no markers are found.
        """
        lower = text.lower()

        # Identify preferred sections
        preferred_sections: list[str] = []
        required_sections:  list[str] = []

        lines = text.split("\n")
        current_mode = "required"
        for line in lines:
            if _PREFERRED_KW.search(line):
                current_mode = "preferred"
            elif _REQUIRED_KW.search(line):
                current_mode = "required"

            if current_mode == "preferred":
                preferred_sections.append(line.lower())
            else:
                required_sections.append(line.lower())

        def _find_skills(blob: str) -> list[str]:
            found = []
            for skill in ALL_SKILLS:
                if re.search(r"\b" + re.escape(skill) + r"\b", blob):
                    found.append(skill)
            return sorted(found)

        required  = _find_skills(" ".join(required_sections))
        preferred = _find_skills(" ".join(preferred_sections))

        # Skills appearing in both → keep only in required
        preferred = [s for s in preferred if s not in required]

        return required, preferred

    # ── experience extraction ─────────────────────────────────────────────────

    @staticmethod
    def _extract_experience(text: str) -> tuple[float, float]:
        """Return (min_years, max_years) from the JD text."""
        for m in _EXP_RE.finditer(text):
            g1, g2, g3, g4 = m.group(1), m.group(2), m.group(3), m.group(4)
            if g1 and g2:
                return float(g1), float(g2)
            if g1:
                return float(g1), float(g1) + 3
            if g3:
                return float(g3), 100.0
            if g4:
                return float(g4), float(g4) + 3
        return 0.0, 100.0

    # ── education extraction ──────────────────────────────────────────────────

    @staticmethod
    def _extract_education(text: str) -> Optional[str]:
        """Return the minimum required education level string."""
        best_idx = -1
        best_level = None
        for m in _DEGREE_RE.finditer(text):
            deg = m.group().lower()
            for idx, level in enumerate(EDUCATION_LEVELS):
                if level in deg and idx > best_idx:
                    best_idx = idx
                    best_level = level
        return best_level

    # ── bracket classification ────────────────────────────────────────────────

    @staticmethod
    def _classify_bracket(years: float) -> Optional[str]:
        for label, (lo, hi) in EXPERIENCE_BRACKETS.items():
            if lo <= years < hi:
                return label
        return None
