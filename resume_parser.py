"""
resume_parser.py
----------------
NLP pipeline that turns raw resume text into a structured ParsedResume.

Pipeline stages (spaCy-based)
------------------------------
1. spaCy en_core_web_lg   → tokenizer → tagger → parser → NER
2. EntityRuler            → injects SKILL entities from skills.json (before NER)
3. section_detector       → custom component that annotates doc._.sections
4. Pure-Python post-proc  → contact info, date ranges, education level
"""

import json
import re
import pathlib
from dataclasses import dataclass, field
from typing import Optional

import spacy
from spacy.language import Language
from spacy.pipeline import EntityRuler

from dateutil import parser as dateparser
import datetime

from config import SPACY_MODEL, EDUCATION_LEVELS


# ── Skills DB ─────────────────────────────────────────────────────────────────

_SKILLS_PATH = pathlib.Path(__file__).parent / "data" / "skills.json"
_SKILLS_DB: dict = json.loads(_SKILLS_PATH.read_text())

# Flatten all skill categories into one set
ALL_SKILLS: set[str] = set()
for _cat in _SKILLS_DB.values():
    ALL_SKILLS.update(s.lower() for s in _cat)


# ── Shared regex patterns ─────────────────────────────────────────────────────

_EMAIL_RE    = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_PHONE_RE    = re.compile(r"(\+?\d[\d\s\-().]{7,}\d)")
_LINKEDIN_RE = re.compile(r"linkedin\.com/in/[\w\-]+", re.I)
_GITHUB_RE   = re.compile(r"github\.com/[\w\-]+", re.I)
_URL_RE      = re.compile(r"https?://\S+", re.I)

_DATE_RANGE_RE = re.compile(
    r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?\d{4}"
    r"\s*[-–—to]+\s*"
    r"(?:((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?\d{4}"
    r"|present|current|now)",
    re.I,
)

_DEGREE_RE = re.compile(
    r"\b(phd|ph\.d|doctorate|postdoc|master(?:s)?|m\.s|mba|m\.b\.a|"
    r"bachelor(?:s)?|b\.s|b\.e|b\.tech|b\.sc|associate|high\s+school|"
    r"diploma|a\.s|a\.a)\b",
    re.I,
)

_TITLE_KW_RE = re.compile(
    r"\b(engineer|developer|architect|analyst|scientist|manager|lead|director|"
    r"consultant|specialist|designer|researcher|intern|coordinator|officer|"
    r"vp|president|head|chief|cto|ceo|cfo|coo)\b",
    re.I,
)

# Section header patterns
_SECTION_PATTERNS = {
    "CONTACT":        r"(contact|personal\s+info|profile|about\s+me)",
    "SUMMARY":        r"(summary|objective|career\s+objective|professional\s+summary|overview)",
    "SKILLS":         r"(skills|technical\s+skills|competencies|expertise|proficiencies)",
    "EXPERIENCE":     r"(experience|work\s+history|employment|professional\s+experience|career\s+history)",
    "EDUCATION":      r"(education|academic|qualifications|degrees|university|college)",
    "PROJECTS":       r"(projects|personal\s+projects|open[\s\-]source)",
    "CERTIFICATIONS": r"(certif|awards|achievements|licenses)",
    "PUBLICATIONS":   r"(publications|research|papers|patents)",
    "LANGUAGES":      r"(languages|spoken\s+languages)",
    "INTERESTS":      r"(interests|hobbies|activities)",
}
_SECTION_RE = {
    label: re.compile(r"^\s*" + pat + r"\s*:?\s*$", re.I | re.M)
    for label, pat in _SECTION_PATTERNS.items()
}


# ── Section detection (standalone — works without spaCy doc) ──────────────────

def detect_sections(text: str) -> list[dict]:
    """Scan raw text for resume section headers; return list of {label, start, end, text}."""
    hits = []
    for label, pattern in _SECTION_RE.items():
        for m in pattern.finditer(text):
            hits.append((m.start(), m.end(), label))
    hits.sort()

    sections = []
    for i, (start, end, label) in enumerate(hits):
        next_start = hits[i + 1][0] if i + 1 < len(hits) else len(text)
        sections.append({
            "label": label,
            "start": end,
            "end":   next_start,
            "text":  text[end:next_start].strip(),
        })
    return sections


# ── spaCy custom component ─────────────────────────────────────────────────────

@Language.component("section_detector")
def section_detector(doc):
    """spaCy pipeline component — annotates doc._.sections via regex."""
    doc._.sections = detect_sections(doc.text)
    return doc


# ── Pipeline factory ───────────────────────────────────────────────────────────

def load_nlp() -> Language:
    """Load en_core_web_lg with EntityRuler (skills) + section_detector component."""
    nlp = spacy.load(SPACY_MODEL, disable=["lemmatizer"])
    if not spacy.tokens.Doc.has_extension("sections"):
        spacy.tokens.Doc.set_extension("sections", default=[])
    # EntityRuler injects SKILL entities before built-in NER runs
    ruler = nlp.add_pipe("entity_ruler", before="ner", name="skill_ruler")
    ruler.add_patterns(_build_skill_patterns())
    nlp.add_pipe("section_detector", last=True)
    return nlp


def _build_skill_patterns() -> list[dict]:
    """Build EntityRuler patterns for every skill in the database."""
    patterns = []
    for skill in ALL_SKILLS:
        tokens = skill.split()
        if len(tokens) == 1:
            patterns.append({"label": "SKILL", "pattern": skill})
        else:
            patterns.append({
                "label": "SKILL",
                "pattern": [{"LOWER": t} for t in tokens],
            })
    return patterns


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ParsedResume:
    raw_text:          str           = ""
    name:              Optional[str] = None
    email:             Optional[str] = None
    phone:             Optional[str] = None
    linkedin:          Optional[str] = None
    github:            Optional[str] = None
    location:          Optional[str] = None
    skills:            list[str]     = field(default_factory=list)
    organizations:     list[str]     = field(default_factory=list)
    job_titles:        list[str]     = field(default_factory=list)
    education:         list[dict]    = field(default_factory=list)
    experience_years:  float         = 0.0
    sections:          list[dict]    = field(default_factory=list)
    certifications:    list[str]     = field(default_factory=list)
    highest_education: Optional[str] = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


# ── Core parser ───────────────────────────────────────────────────────────────

class ResumeParser:
    """spaCy-based resume parser using en_core_web_lg + EntityRuler + section_detector."""

    def __init__(self, nlp: Optional[Language] = None):
        self.nlp = nlp or load_nlp()

    # ── public ────────────────────────────────────────────────────────────────

    def parse(self, text: str) -> ParsedResume:
        """Parse raw resume text into a structured ParsedResume."""
        result = ParsedResume(raw_text=text)
        doc = self.nlp(text)                    # single spaCy call runs all pipes

        result.sections      = doc._.sections
        result.skills        = self._extract_skills(doc)
        result.organizations = self._extract_orgs(doc)
        result.job_titles    = self._extract_job_titles(doc)
        result.name          = self._extract_name(doc, text)
        result.location      = self._extract_location(doc)
        result.education     = self._extract_education(result.sections, text)
        result.highest_education = self._highest_education(result.education)

        result.email          = self._extract_email(text)
        result.phone          = self._extract_phone(text)
        result.linkedin       = self._extract_linkedin(text)
        result.github         = self._extract_github(text)
        result.experience_years = self._compute_experience(text)
        result.certifications = self._extract_certifications(text)

        return result

    # ── spaCy NER extractors ──────────────────────────────────────────────────

    @staticmethod
    def _extract_name(doc, text: str) -> Optional[str]:
        for ent in doc.ents:
            if ent.label_ == "PERSON" and ent.start_char < 400:
                name = ent.text.strip()
                if 3 < len(name) < 60:
                    return name
        return None

    @staticmethod
    def _extract_location(doc) -> Optional[str]:
        for ent in doc.ents:
            if ent.label_ in ("GPE", "LOC"):
                return ent.text.strip()
        return None

    @staticmethod
    def _extract_orgs(doc) -> list[str]:
        seen, orgs = set(), []
        for ent in doc.ents:
            if ent.label_ == "ORG":
                org = ent.text.strip()
                key = org.lower()
                if key not in seen and len(key) > 1:
                    seen.add(key)
                    orgs.append(org)
        return orgs

    @staticmethod
    def _extract_skills(doc) -> list[str]:
        """Collect SKILL entities injected by the EntityRuler."""
        seen, skills = set(), []
        for ent in doc.ents:
            if ent.label_ == "SKILL":
                s = ent.text.lower()
                if s not in seen:
                    seen.add(s)
                    skills.append(s)
        return skills

    @staticmethod
    def _extract_job_titles(doc) -> list[str]:
        """Find job title noun chunks using spaCy dependency parse."""
        seen, titles = set(), []
        for chunk in doc.noun_chunks:
            if _TITLE_KW_RE.search(chunk.text):
                t = chunk.text.strip()
                key = t.lower()
                if key not in seen and 4 < len(t) < 80:
                    seen.add(key)
                    titles.append(t)
            if len(titles) >= 10:
                break
        return titles

    # ── Contact extraction (pure regex) ──────────────────────────────────────

    @staticmethod
    def _extract_email(text: str) -> Optional[str]:
        m = _EMAIL_RE.search(text)
        return m.group().lower() if m else None

    @staticmethod
    def _extract_phone(text: str) -> Optional[str]:
        cleaned = _URL_RE.sub("", text)
        m = _PHONE_RE.search(cleaned)
        return m.group().strip() if m else None

    @staticmethod
    def _extract_linkedin(text: str) -> Optional[str]:
        m = _LINKEDIN_RE.search(text)
        return m.group() if m else None

    @staticmethod
    def _extract_github(text: str) -> Optional[str]:
        m = _GITHUB_RE.search(text)
        return m.group() if m else None

    # ── Experience calculation (pure Python) ──────────────────────────────────

    @staticmethod
    def _compute_experience(text: str) -> float:
        """Parse date ranges, merge overlapping intervals, return total years."""
        today = datetime.date.today()
        intervals: list[tuple[datetime.date, datetime.date]] = []

        for m in _DATE_RANGE_RE.finditer(text):
            raw   = m.group()
            parts = re.split(r"[-–—to]+", raw, maxsplit=1)
            if len(parts) != 2:
                continue
            start_str, end_str = parts[0].strip(), parts[1].strip()

            try:
                start_date = dateparser.parse(
                    start_str, default=datetime.datetime(2000, 1, 1)
                ).date()
            except Exception:
                continue

            if re.match(r"(present|current|now)", end_str, re.I):
                end_date = today
            else:
                try:
                    end_date = dateparser.parse(
                        end_str, default=datetime.datetime(2000, 12, 31)
                    ).date()
                except Exception:
                    continue

            if start_date < end_date <= today:
                intervals.append((start_date, end_date))

        if not intervals:
            return 0.0

        intervals.sort()
        merged = [list(intervals[0])]
        for start, end in intervals[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])

        total_days = sum((e - s).days for s, e in merged)
        return round(total_days / 365.25, 1)

    # ── Education extraction ──────────────────────────────────────────────────

    @staticmethod
    def _extract_education(sections: list[dict], full_text: str) -> list[dict]:
        """Scan the EDUCATION section (or full text) for degree mentions."""
        edu_text = next(
            (s["text"] for s in sections if s["label"] == "EDUCATION"),
            full_text,
        )
        entries = []
        for line in edu_text.split("\n"):
            line = line.strip()
            if not line:
                continue
            deg_match = _DEGREE_RE.search(line)
            if deg_match:
                year_match = re.search(r"\b(19|20)\d{2}\b", line)
                entries.append({
                    "degree":   deg_match.group().strip(),
                    "raw_line": line,
                    "year":     int(year_match.group()) if year_match else None,
                })
        return entries

    @staticmethod
    def _highest_education(education: list[dict]) -> Optional[str]:
        best_idx, best_label = -1, None
        for entry in education:
            deg = entry["degree"].lower()
            for idx, level in enumerate(EDUCATION_LEVELS):
                if level in deg and idx > best_idx:
                    best_idx   = idx
                    best_label = level
        return best_label

    # ── Certifications (pure regex) ───────────────────────────────────────────

    @staticmethod
    def _extract_certifications(text: str) -> list[str]:
        cert_kw = _SKILLS_DB.get("certifications_keywords", [])
        pattern = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in cert_kw) + r")\b[^\n]{0,60}",
            re.I,
        )
        return list({m.group().strip() for m in pattern.finditer(text)})
