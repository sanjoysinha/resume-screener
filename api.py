"""
api.py
------
FastAPI REST wrapper around ResumeScreener.

Endpoints
---------
  GET  /health    — liveness check
  POST /screen    — multipart: resume files + jd text → screening results

Run
---
  uvicorn api:app --reload --host 0.0.0.0 --port 8000

Swagger UI available at http://localhost:8000/docs
"""

from __future__ import annotations

import pathlib
import tempfile
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from file_handler import FileTypeError
from screener import ResumeScreener
from schemas import CandidateOut, ScoreOut, ScreenBatchResponse, ScreeningResultOut


# ── Startup / shutdown ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy ML models once at startup; store on app.state."""
    print("Starting up — loading models (this may take ~30 s on first run) …")
    app.state.screener = ResumeScreener()
    print("API ready.")
    yield
    # nothing to clean up


app = FastAPI(
    title="NLP Resume Screener API",
    description=(
        "Screen resumes against a job description using BERT NER + SBERT. "
        "Upload one or more PDF/DOCX files alongside a plain-text JD."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["meta"])
def health():
    """Liveness check — confirms models are loaded."""
    loaded = hasattr(app.state, "screener")
    return {"status": "ok", "models_loaded": loaded}


@app.post("/screen", response_model=ScreenBatchResponse, tags=["screening"])
async def screen(
    resumes: List[UploadFile] = File(..., description="One or more .pdf / .docx resume files"),
    jd: str = Form(..., description="Plain-text job description"),
    title: str = Form("", description="Job title (optional)"),
):
    """
    Screen one or more resumes against a job description.

    - **resumes**: upload `.pdf` or `.docx` files (multiple allowed)
    - **jd**: plain-text job description
    - **title**: optional job title for display / JD parsing context
    """
    if not resumes:
        raise HTTPException(status_code=422, detail="At least one resume file is required.")

    screener: ResumeScreener = app.state.screener
    tmp_paths: list[str] = []

    try:
        # Save uploads to temp files preserving extension (file_handler needs it)
        for upload in resumes:
            suffix = pathlib.Path(upload.filename or "resume").suffix.lower()
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix
            ) as tmp:
                tmp.write(await upload.read())
                tmp_paths.append(tmp.name)

        # Validate extensions before running the full pipeline
        invalid = [
            resumes[i].filename
            for i, p in enumerate(tmp_paths)
            if pathlib.Path(p).suffix.lower() not in {".pdf", ".docx"}
        ]
        if invalid:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported file type(s): {', '.join(invalid)}. Only .pdf and .docx are accepted.",
            )

        raw_results = screener.screen_batch(
            resume_paths=tmp_paths,
            jd_text=jd,
            job_title=title,
        )
        json_results = screener.export_json(raw_results)

    except FileTypeError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    finally:
        # Always clean up temp files
        for p in tmp_paths:
            try:
                pathlib.Path(p).unlink(missing_ok=True)
            except OSError:
                pass

    # Restore original filenames (temp paths were used internally)
    original_names = [u.filename or "unknown" for u in resumes]
    for entry, orig in zip(json_results, original_names):
        entry["file"] = orig

    # Build typed response
    results_out: list[ScreeningResultOut] = []
    for entry in json_results:
        candidate = (
            CandidateOut(**entry["candidate"]) if entry.get("candidate") else None
        )
        score = ScoreOut(**entry["score"]) if entry.get("score") else None
        results_out.append(
            ScreeningResultOut(
                file=entry["file"],
                error=entry.get("error"),
                candidate=candidate,
                score=score,
            )
        )

    ok_results = [r for r in results_out if r.score]
    shortlisted = sum(1 for r in ok_results if r.score.verdict == "SHORTLISTED")
    review      = sum(1 for r in ok_results if r.score.verdict == "REVIEW")
    rejected    = sum(1 for r in ok_results if r.score.verdict == "REJECTED")

    return ScreenBatchResponse(
        job_title=title or "N/A",
        total=len(results_out),
        shortlisted=shortlisted,
        review=review,
        rejected=rejected,
        results=results_out,
    )
