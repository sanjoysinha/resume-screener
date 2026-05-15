"""
scorer.py
---------
Scores a ParsedResume against a JobSpec on four dimensions:

  1. Skill Match      – required/preferred skill overlap            (rule-based)
  2. Experience Match – candidate years vs JD range                (rule-based)
  3. Education Match  – candidate level vs JD minimum              (rule-based)
  4. Semantic Match   – resume ↔ JD cosine similarity              (spaCy)

Semantic scoring uses spaCy word vectors (doc.similarity) from en_core_web_lg.

Final score is a weighted average defined in config.WEIGHTS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import spacy

from config import EDUCATION_LEVELS, WEIGHTS, SHORTLIST_THRESHOLD, REJECT_THRESHOLD
from resume_parser import ParsedResume
from jd_parser import JobSpec


# ── Score container ───────────────────────────────────────────────────────────

@dataclass
class ScoreBreakdown:
    skills_score:      float     = 0.0   # 0–100
    experience_score:  float     = 0.0   # 0–100
    education_score:   float     = 0.0   # 0–100
    semantic_score:    float     = 0.0   # 0–100  ← now powered by SBERT
    overall:           float     = 0.0   # 0–100
    verdict:           str       = ""    # SHORTLISTED / REVIEW / REJECTED

    matched_required:  list[str] = None
    matched_preferred: list[str] = None
    missing_required:  list[str] = None

    def __post_init__(self):
        if self.matched_required  is None: self.matched_required  = []
        if self.matched_preferred is None: self.matched_preferred = []
        if self.missing_required  is None: self.missing_required  = []


# ── Scorer ────────────────────────────────────────────────────────────────────

class Scorer:
    """Scores resumes against a job spec using spaCy word vectors for semantic similarity."""

    def __init__(self, nlp: Optional[spacy.Language] = None):
        self.nlp = nlp   # used only for semantic similarity via word vectors

    def score(self, resume: ParsedResume, spec: JobSpec) -> ScoreBreakdown:
        bd = ScoreBreakdown()

        bd.skills_score, bd.matched_required, bd.matched_preferred, bd.missing_required = \
            self._skill_score(resume, spec)

        bd.experience_score = self._experience_score(resume, spec)
        bd.education_score  = self._education_score(resume, spec)
        bd.semantic_score   = self._semantic_score(resume, spec)

        bd.overall = round(
            WEIGHTS["skills"]     * bd.skills_score
            + WEIGHTS["experience"] * bd.experience_score
            + WEIGHTS["education"]  * bd.education_score
            + WEIGHTS["semantic"]   * bd.semantic_score,
            2,
        )

        if bd.overall >= SHORTLIST_THRESHOLD:
            bd.verdict = "SHORTLISTED"
        elif bd.overall <= REJECT_THRESHOLD:
            bd.verdict = "REJECTED"
        else:
            bd.verdict = "REVIEW"

        return bd

    # ── 1. Skill Score (unchanged — pure rule-based, no NLP model) ───────────

    @staticmethod
    def _skill_score(
        resume: ParsedResume, spec: JobSpec
    ) -> tuple[float, list[str], list[str], list[str]]:
        """
        Required skills  → 70% of skill score
        Preferred skills → 30% of skill score
        """
        candidate_skills = set(s.lower() for s in resume.skills)

        matched_req  = [s for s in spec.required_skills  if s in candidate_skills]
        matched_pref = [s for s in spec.preferred_skills if s in candidate_skills]
        missing_req  = [s for s in spec.required_skills  if s not in candidate_skills]

        req_score  = (len(matched_req)  / max(len(spec.required_skills),  1)) * 100
        pref_score = (len(matched_pref) / max(len(spec.preferred_skills), 1)) * 100

        if not spec.preferred_skills:
            pref_score = 100.0

        total = 0.70 * req_score + 0.30 * pref_score
        return round(total, 2), matched_req, matched_pref, missing_req

    # ── 2. Experience Score (unchanged — pure rule-based) ─────────────────────

    @staticmethod
    def _experience_score(resume: ParsedResume, spec: JobSpec) -> float:
        years     = resume.experience_years
        lo, hi    = spec.min_experience, spec.max_experience

        if lo <= years <= hi:
            return 100.0
        if years < lo:
            return max(0.0, round(100.0 - (lo - years) * 10, 2))
        # Over-qualified: slight penalty
        return max(60.0, round(100.0 - (years - hi) * 5, 2))

    # ── 3. Education Score (unchanged — pure rule-based) ──────────────────────

    @staticmethod
    def _education_score(resume: ParsedResume, spec: JobSpec) -> float:
        if spec.required_education is None:
            return 100.0
        if resume.highest_education is None:
            return 20.0
        try:
            req_idx  = EDUCATION_LEVELS.index(spec.required_education)
            cand_idx = EDUCATION_LEVELS.index(resume.highest_education)
        except ValueError:
            return 50.0

        if cand_idx >= req_idx:
            return 100.0
        return max(0.0, round(100.0 - (req_idx - cand_idx) * 25, 2))

    # ── 4. Semantic Score (spaCy word vectors) ────────────────────────────────

    def _semantic_score(self, resume: ParsedResume, spec: JobSpec) -> float:
        """Cosine similarity between resume and JD using spaCy averaged word vectors."""
        if self.nlp is None:
            return 50.0
        try:
            doc_resume = self.nlp(resume.raw_text[:3000])
            doc_jd     = self.nlp(spec.raw_text[:3000])
            if not doc_resume.has_vector or not doc_jd.has_vector:
                return 50.0
            sim = doc_resume.similarity(doc_jd)
            return round(sim * 100, 2)
        except Exception:
            return 50.0
