"""
schemas.py
----------
Pydantic response models for the FastAPI layer.
These mirror the existing dataclasses (ParsedResume, ScoreBreakdown,
ScreeningResult) so FastAPI can validate and serialise responses automatically.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class CandidateOut(BaseModel):
    name: Optional[str]
    email: Optional[str]
    phone: Optional[str]
    location: Optional[str]
    experience_years: float
    highest_education: Optional[str]
    skills: list[str]
    certifications: list[str]


class ScoreOut(BaseModel):
    overall: float
    verdict: str
    skills_score: float
    experience_score: float
    education_score: float
    semantic_score: float
    matched_required: list[str]
    matched_preferred: list[str]
    missing_required: list[str]


class ScreeningResultOut(BaseModel):
    file: str
    error: Optional[str]
    candidate: Optional[CandidateOut] = None
    score: Optional[ScoreOut] = None


class ScreenBatchResponse(BaseModel):
    job_title: str
    total: int
    shortlisted: int
    review: int
    rejected: int
    results: list[ScreeningResultOut]
