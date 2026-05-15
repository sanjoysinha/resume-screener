"""
screener.py
-----------
Orchestrator: ties together file_handler → resume_parser → jd_parser → scorer.

Model loading:
    load_nlp() → spacy.load("en_core_web_lg") + EntityRuler + section_detector
    One model object passed to both ResumeParser and Scorer.

Usage
-----
    from screener import ResumeScreener

    screener = ResumeScreener()
    results  = screener.screen_batch(
        resume_paths=["alice.pdf", "bob.docx"],
        jd_text=open("sample_jd.txt").read(),
        job_title="Senior ML Engineer",
    )
    screener.print_report(results)
"""

from __future__ import annotations

import pathlib
from typing import Optional

from colorama import Fore, Style, init as colorama_init

from file_handler import extract_text, FileTypeError

from resume_parser import ResumeParser, ParsedResume, load_nlp

from jd_parser import JDParser, JobSpec
from scorer import Scorer, ScoreBreakdown

colorama_init(autoreset=True)


# ── Result container ──────────────────────────────────────────────────────────

class ScreeningResult:
    def __init__(
        self,
        file_path: str,
        resume:    Optional[ParsedResume],
        spec:      JobSpec,
        score:     Optional[ScoreBreakdown],
        error:     Optional[str] = None,
    ):
        self.file_path = file_path
        self.filename  = pathlib.Path(file_path).name
        self.resume    = resume
        self.spec      = spec
        self.score     = score
        self.error     = error

    @property
    def ok(self) -> bool:
        return self.error is None


# ── Main Screener ─────────────────────────────────────────────────────────────

class ResumeScreener:
    """High-level API for screening one or many resumes against a job description."""

    def __init__(self):
        print("Loading spaCy model (en_core_web_lg) … (first run may take a few seconds)")
        nlp = load_nlp()
        self.resume_parser = ResumeParser(nlp=nlp)
        self.jd_parser     = JDParser()
        self.scorer        = Scorer(nlp=nlp)
        print("Model ready.\n")

    # ── single resume ─────────────────────────────────────────────────────────

    def screen(self, file_path: str, spec: JobSpec) -> ScreeningResult:
        """Parse and score a single resume file."""
        try:
            text   = extract_text(file_path)
            resume = self.resume_parser.parse(text)
            score  = self.scorer.score(resume, spec)
            return ScreeningResult(file_path, resume, spec, score)
        except (FileNotFoundError, FileTypeError, ValueError) as exc:
            return ScreeningResult(file_path, None, spec, None, error=str(exc))
        except Exception as exc:
            return ScreeningResult(file_path, None, spec, None, error=f"Unexpected: {exc}")

    # ── batch ─────────────────────────────────────────────────────────────────

    def screen_batch(
        self,
        resume_paths: list[str],
        jd_text:      str,
        job_title:    str = "",
    ) -> list[ScreeningResult]:
        """Parse a JD and screen all resumes, returning ranked results."""
        spec    = self.jd_parser.parse(jd_text, title=job_title)
        results = [self.screen(p, spec) for p in resume_paths]

        # Sort: errors last, then by overall score descending
        results.sort(
            key=lambda r: (not r.ok, -(r.score.overall if r.score else 0))
        )
        return results

    # ── reporting ─────────────────────────────────────────────────────────────

    @staticmethod
    def print_report(results: list[ScreeningResult]) -> None:
        if not results:
            print("No results to display.")
            return
        spec = results[0].spec
        _print_header(spec)
        for rank, result in enumerate(results, 1):
            _print_candidate(rank, result)
        _print_summary(results)

    @staticmethod
    def export_json(results: list[ScreeningResult]) -> list[dict]:
        out = []
        for r in results:
            entry: dict = {"file": r.filename, "error": r.error}
            if r.resume:
                entry["candidate"] = {
                    "name":              r.resume.name,
                    "email":             r.resume.email,
                    "phone":             r.resume.phone,
                    "location":          r.resume.location,
                    "experience_years":  r.resume.experience_years,
                    "highest_education": r.resume.highest_education,
                    "skills":            r.resume.skills,
                    "certifications":    r.resume.certifications,
                }
            if r.score:
                entry["score"] = {
                    "overall":           r.score.overall,
                    "verdict":           r.score.verdict,
                    "skills_score":      r.score.skills_score,
                    "experience_score":  r.score.experience_score,
                    "education_score":   r.score.education_score,
                    "semantic_score":    r.score.semantic_score,
                    "matched_required":  r.score.matched_required,
                    "matched_preferred": r.score.matched_preferred,
                    "missing_required":  r.score.missing_required,
                }
            out.append(entry)
        return out


# ── Pretty-print helpers ──────────────────────────────────────────────────────

def _verdict_color(verdict: str) -> str:
    return {
        "SHORTLISTED": Fore.GREEN,
        "REVIEW":      Fore.YELLOW,
        "REJECTED":    Fore.RED,
    }.get(verdict, "")


def _bar(score: float, width: int = 20) -> str:
    filled = int(score / 100 * width)
    return "[" + "█" * filled + "░" * (width - filled) + f"] {score:5.1f}%"


def _print_header(spec: JobSpec) -> None:
    print("\n" + "═" * 70)
    print(f"  JOB: {spec.title or 'N/A'}")
    print(f"  Required skills  : {', '.join(spec.required_skills[:8]) or 'N/A'}")
    print(f"  Preferred skills : {', '.join(spec.preferred_skills[:5]) or 'N/A'}")
    print(f"  Experience range : {spec.min_experience}–{spec.max_experience} yrs")
    print(f"  Education min    : {spec.required_education or 'N/A'}")
    print("═" * 70)


def _print_candidate(rank: int, r: ScreeningResult) -> None:
    print(f"\n  #{rank}  {r.filename}")
    if not r.ok:
        print(f"       {Fore.RED}ERROR: {r.error}{Style.RESET_ALL}")
        return

    sc    = r.score
    rv    = r.resume
    color = _verdict_color(sc.verdict)

    print(f"       Candidate : {rv.name or 'Unknown'}")
    print(f"       Contact   : {rv.email or '—'}  |  {rv.phone or '—'}")
    print(f"       Location  : {rv.location or '—'}")
    print(f"       Exp       : {rv.experience_years} yrs  |  Edu: {rv.highest_education or '—'}")
    print()
    print(f"       Verdict   : {color}{sc.verdict}{Style.RESET_ALL}")
    print(f"       Overall   : {_bar(sc.overall)}")
    print(f"       Skills    : {_bar(sc.skills_score)}")
    print(f"       Experience: {_bar(sc.experience_score)}")
    print(f"       Education : {_bar(sc.education_score)}")
    print(f"       Semantic  : {_bar(sc.semantic_score)}  ← SBERT cosine sim")
    print()
    if sc.matched_required:
        print(f"       ✓ Required matched : {', '.join(sc.matched_required[:6])}")
    if sc.missing_required:
        print(f"       ✗ Missing required : {', '.join(sc.missing_required[:6])}")
    if sc.matched_preferred:
        print(f"       + Preferred matched: {', '.join(sc.matched_preferred[:4])}")
    print("  " + "─" * 66)


def _print_summary(results: list[ScreeningResult]) -> None:
    ok          = [r for r in results if r.ok]
    shortlisted = [r for r in ok if r.score and r.score.verdict == "SHORTLISTED"]
    review      = [r for r in ok if r.score and r.score.verdict == "REVIEW"]
    rejected    = [r for r in ok if r.score and r.score.verdict == "REJECTED"]
    errors      = [r for r in results if not r.ok]

    print("\n  SUMMARY")
    print(f"  Total screened : {len(results)}")
    print(f"  {Fore.GREEN}Shortlisted    : {len(shortlisted)}{Style.RESET_ALL}")
    print(f"  {Fore.YELLOW}For Review     : {len(review)}{Style.RESET_ALL}")
    print(f"  {Fore.RED}Rejected       : {len(rejected)}{Style.RESET_ALL}")
    if errors:
        print(f"  {Fore.RED}Errors         : {len(errors)}{Style.RESET_ALL}")
    print("═" * 70 + "\n")
