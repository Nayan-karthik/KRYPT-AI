"""CLI runner for the multi-agent Resume Screening & Evaluation System."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from config import BASE_DIR, MissingAPIKeyError, SAMPLE_DATA_DIR, SAMPLE_RESUMES_DIR
from generate_sample_data import generate_all
from models import RankResult
from parsers import SUPPORTED_EXTENSIONS, ResumeDocument, load_jd_text, load_resume_document
from pipeline import ScreeningPipeline, ScreeningResult


def collect_sample_resumes() -> List[ResumeDocument]:
    """Load the 15 unique sample resumes (preferring .pdf when both .pdf and .txt exist)."""
    if not SAMPLE_RESUMES_DIR.exists() or not any(SAMPLE_RESUMES_DIR.iterdir()):
        generate_all(create_pdfs=True)

    by_stem: Dict[str, Path] = {}
    for path in sorted(SAMPLE_RESUMES_DIR.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        stem = path.stem
        # Prefer .pdf over .txt if both exist so we exercise PDF extraction cleanly
        if stem not in by_stem or path.suffix.lower() == ".pdf":
            by_stem[stem] = path

    return [load_resume_document(path) for path in sorted(by_stem.values())]


def collect_resumes_from_path(target: Path) -> List[ResumeDocument]:
    """Load resume files from a directory or a single file path."""
    if target.is_file():
        return [load_resume_document(target)]
    if target.is_dir():
        files = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        return [load_resume_document(p) for p in files]
    raise FileNotFoundError(f"Resume path not found: {target}")


def print_leaderboard(title: str, result: ScreeningResult) -> None:
    """Print a formatted leaderboard table to stdout."""
    print("\n" + "=" * 96)
    print(f" {title}")
    print(
        f" Role: {result.jd.job_title} | Candidates: {len(result.rankings)} | "
        f"Cache Hits: {result.cache_hits} | Cache Misses: {result.cache_misses} | "
        f"Time: {result.elapsed_seconds:.2f}s"
    )
    print("=" * 96)
    header = (
        f"{'Rank':<5} {'Delta':<7} {'Candidate':<26} {'Fit %':<8} "
        f"{'Tier':<14} {'Recall':<8} {'Prec.':<8} {'Missing Info'}"
    )
    print(header)
    print("-" * 96)
    for r in result.rankings:
        missing_str = ", ".join(r.missing_info_flags[:3]) if r.missing_info_flags else "None"
        if len(r.missing_info_flags) > 3:
            missing_str += f" (+{len(r.missing_info_flags) - 3})"
        print(
            f"#{r.rank:<4} {r.rank_delta_display:<7} {r.full_name[:25]:<26} "
            f"{r.fit_percentage:>5.1f}%  {r.tier:<14} "
            f"{r.skill_recall * 100:>5.1f}%  {r.skill_precision * 100:>5.1f}%  {missing_str}"
        )
    print("=" * 96 + "\n")


def save_outputs(result: ScreeningResult, output_dir: Path, prefix: str = "initial") -> None:
    """Persist leaderboard CSV/JSON and individual candidate reports."""
    run_dir = output_dir / prefix
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Leaderboard CSV
    csv_path = run_dir / "leaderboard.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Rank",
            "Rank Delta",
            "Candidate ID",
            "Full Name",
            "Fit %",
            "Tier",
            "Must-Have Score",
            "Relevant Exp Score",
            "Nice-to-Have Score",
            "Education/Certs Score",
            "Skill Recall",
            "Skill Precision",
            "Penalty Applied",
            "Missing Info Flags",
            "Missing JD Criteria",
        ])
        for r in result.rankings:
            writer.writerow([
                r.rank,
                r.rank_delta_display,
                r.candidate_id,
                r.full_name,
                r.fit_percentage,
                r.tier,
                r.must_have_skills_score,
                r.relevant_experience_score,
                r.nice_to_have_skills_score,
                r.education_and_certs_score,
                r.skill_recall,
                r.skill_precision,
                r.penalty_applied,
                "; ".join(r.missing_info_flags),
                "; ".join(r.missing_jd_criteria),
            ])

    # Full JSON bundle
    summary_payload = {
        "job_requirements": result.jd.model_dump(),
        "cache_hits": result.cache_hits,
        "cache_misses": result.cache_misses,
        "elapsed_seconds": result.elapsed_seconds,
        "rankings": [r.model_dump() for r in result.rankings],
    }
    (run_dir / "leaderboard.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    # Individual reports (.md and .json)
    for r in result.rankings:
        rep = result.reports[r.candidate_id]
        safe_name = "".join(
            c if c.isalnum() or c in ("-", "_") else "_" for c in r.full_name.lower()
        ).strip("_") or r.candidate_id
        stem = f"{r.rank:02d}_{safe_name}"
        (reports_dir / f"{stem}.md").write_text(rep.markdown_report, encoding="utf-8")
        (reports_dir / f"{stem}.json").write_text(rep.model_dump_json(indent=2), encoding="utf-8")

    print(f"Saved results and {len(result.rankings)} evaluation reports to: {run_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Resume Screening & Evaluation CLI"
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Run using generated sample_data/jd_initial.txt and 15 sample resumes.",
    )
    parser.add_argument("--jd", type=Path, help="Path to Job Description (.txt/.pdf/.docx).")
    parser.add_argument("--resumes", type=Path, help="Path to resume file or directory.")
    parser.add_argument(
        "--rerank-jd",
        type=Path,
        help="Optional second JD path to demonstrate cached dynamic reranking & rank deltas.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "outputs",
        help="Directory to write CSV, JSON, and Markdown reports.",
    )
    args = parser.parse_args()

    try:
        if args.use_sample or (args.jd is None and args.resumes is None):
            if not (SAMPLE_DATA_DIR / "jd_initial.txt").exists():
                generate_all(create_pdfs=True)
            jd_path = args.jd or (SAMPLE_DATA_DIR / "jd_initial.txt")
            documents = collect_sample_resumes()
            rerank_jd_path = args.rerank_jd or (SAMPLE_DATA_DIR / "jd_updated.txt")
        else:
            if args.jd is None or args.resumes is None:
                parser.error("Provide both --jd and --resumes, or pass --use-sample.")
                return 2
            jd_path = args.jd
            documents = collect_resumes_from_path(args.resumes)
            rerank_jd_path = args.rerank_jd

        pipeline = ScreeningPipeline()
        print(f"Loaded {len(documents)} resumes. Parsing JD from {jd_path}...")
        jd_initial = pipeline.parse_jd(load_jd_text(jd_path))
        initial_result = pipeline.screen(documents, jd_initial)
        print_leaderboard("INITIAL SCREENING LEADERBOARD", initial_result)
        save_outputs(initial_result, args.output_dir, prefix="initial")

        if rerank_jd_path and rerank_jd_path.exists():
            print(f"Running dynamic rerank against updated JD: {rerank_jd_path} (using cached profiles)...")
            jd_updated = pipeline.parse_jd(load_jd_text(rerank_jd_path))
            profiles_list = list(initial_result.profiles.values())
            reranked_result = pipeline.rerank(
                profiles=profiles_list,
                jd=jd_updated,
                previous_rankings=initial_result.rank_map(),
            )
            print_leaderboard("RERANKED LEADERBOARD (WITH RANK DELTAS)", reranked_result)
            save_outputs(reranked_result, args.output_dir, prefix="reranked")

        return 0
    except MissingAPIKeyError as exc:
        print(f"\n[Configuration Error] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
