"""
Central configuration for the Resume Screener.
"""

ALLOWED_EXTENSIONS = {".pdf", ".docx"}

# Minimum score thresholds
SHORTLIST_THRESHOLD = 60   # % overall score to auto-shortlist
REJECT_THRESHOLD    = 30   # % overall score to auto-reject

# Scoring weights (must sum to 1.0)
WEIGHTS = {
    "skills":     0.45,
    "experience": 0.30,
    "education":  0.15,
    "semantic":   0.10,   # whole-resume vs JD embedding cosine similarity
}

# Education level hierarchy (higher index = higher qualification)
EDUCATION_LEVELS = [
    "high school",
    "associate",
    "bachelor",
    "master",
    "mba",
    "phd",
    "postdoc",
]

# Experience bracket boundaries (years)
EXPERIENCE_BRACKETS = {
    "entry":  (0, 2),
    "junior": (2, 4),
    "mid":    (4, 7),
    "senior": (7, 12),
    "lead":   (12, 100),
}

# ── TRANSFORMER MODELS (commented out — replaced by spaCy below) ─────────────
# SBERT_MODEL = "all-MiniLM-L6-v2"
# NER_MODEL   = "dslim/bert-base-NER"

# ── SPACY MODEL (active) ───────────────────────────────────────────────────────
SPACY_MODEL = "en_core_web_lg"
