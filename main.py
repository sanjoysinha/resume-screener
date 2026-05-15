"""
main.py
-------
CLI entry point for the Resume Screener.

Usage
-----
    # Screen multiple resumes against a JD file
    python main.py screen --jd jd.txt --resumes alice.pdf bob.docx --title "ML Engineer"

    # Output results as JSON
    python main.py screen --jd jd.txt --resumes *.pdf --json

    # Screen a single resume (interactive JD paste)
    python main.py screen --resumes alice.pdf --jd jd.txt
"""

import argparse
import json
import sys

from screener import ResumeScreener


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="resume-screener",
        description="NLP-powered resume screening tool (PDF & DOCX only)",
    )
    sub = ap.add_subparsers(dest="command")

    # ── screen ────────────────────────────────────────────────────────────────
    screen_cmd = sub.add_parser("screen", help="Screen resumes against a job description")
    screen_cmd.add_argument(
        "--jd", required=True, metavar="JD_FILE",
        help="Path to a plain-text job description file",
    )
    screen_cmd.add_argument(
        "--resumes", nargs="+", required=True, metavar="FILE",
        help="One or more resume files (.pdf or .docx)",
    )
    screen_cmd.add_argument(
        "--title", default="", metavar="JOB_TITLE",
        help="Human-readable job title (e.g. 'Senior ML Engineer')",
    )
    screen_cmd.add_argument(
        "--json", action="store_true",
        help="Output results as JSON instead of the human-readable report",
    )
    screen_cmd.add_argument(
        "--out", metavar="OUTPUT_FILE",
        help="Write JSON output to a file (requires --json)",
    )

    return ap


def main() -> None:
    ap = _build_parser()
    args = ap.parse_args()

    if args.command is None:
        ap.print_help()
        sys.exit(0)

    if args.command == "screen":
        # Read JD
        try:
            jd_text = open(args.jd, encoding="utf-8").read()
        except FileNotFoundError:
            print(f"ERROR: JD file not found: {args.jd}", file=sys.stderr)
            sys.exit(1)

        screener = ResumeScreener()
        results  = screener.screen_batch(
            resume_paths=args.resumes,
            jd_text=jd_text,
            job_title=args.title,
        )

        if args.json:
            payload = json.dumps(screener.export_json(results), indent=2)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                print(f"Results written to {args.out}")
            else:
                print(payload)
        else:
            screener.print_report(results)


if __name__ == "__main__":
    main()
