"""Deterministic decision analytics, score explainability, and blind-hiring redaction."""

from __future__ import annotations

from datetime import date
from itertools import combinations
import re
from typing import Dict, List, Optional, Set, Tuple

from models import CandidateProfile, EvaluationReport, JobRequirements, RankResult
from pipeline import ScreeningResult


def display_candidate_name(rank: int, full_name: str, blind_mode: bool = False) -> str:
    """Return anonymized label when Blind Screening Mode is enabled."""
    if blind_mode:
        return f"Candidate #{rank:02d}"
    return full_name


def redact_markdown_report(
    report: EvaluationReport,
    profile: CandidateProfile,
    blind_mode: bool = False,
) -> str:
    """Mask PII (name, email, phone, location, institutions) for de-biased review."""
    text = report.markdown_report
    if not blind_mode:
        return text

    alias = display_candidate_name(report.rank, report.full_name, blind_mode=True)
    replacements: List[Tuple[str, str]] = []

    if profile.full_name and profile.full_name != "Not Provided":
        replacements.append((profile.full_name, alias))
        for part in profile.full_name.split():
            if len(part) >= 3:
                replacements.append((part, alias))
    if profile.email:
        replacements.append((profile.email, "[REDACTED EMAIL]"))
    if profile.phone:
        replacements.append((profile.phone, "[REDACTED PHONE]"))
    if profile.location:
        replacements.append((profile.location, "[REDACTED LOCATION]"))
    for edu in profile.education:
        if edu.institution:
            replacements.append((edu.institution, "[REDACTED INSTITUTION]"))

    # Replace longest strings first so partial tokens don't mangle full phrases
    for target, replacement in sorted(replacements, key=lambda x: -len(x[0])):
        if target:
            text = text.replace(target, replacement)

    return text


def compute_score_attribution(
    rank_res: RankResult,
    jd: JobRequirements,
) -> List[Dict[str, object]]:
    """Return deterministic weighted point contribution per category plus penalties."""
    w = jd.weights.normalized()
    must_pts = round(10.0 * w.must_have_skills * rank_res.must_have_skills_score, 2)
    exp_pts = round(10.0 * w.relevant_experience * rank_res.relevant_experience_score, 2)
    nice_pts = round(10.0 * w.nice_to_have_skills * rank_res.nice_to_have_skills_score, 2)
    edu_pts = round(10.0 * w.education_and_certs * rank_res.education_and_certs_score, 2)

    return [
        {
            "Component": f"Must-Have Skills ({w.must_have_skills * 100:.0f}%)",
            "Sub-Score (/10)": rank_res.must_have_skills_score,
            "Weighted Points": must_pts,
        },
        {
            "Component": f"Relevant Experience ({w.relevant_experience * 100:.0f}%)",
            "Sub-Score (/10)": rank_res.relevant_experience_score,
            "Weighted Points": exp_pts,
        },
        {
            "Component": f"Nice-to-Have Skills ({w.nice_to_have_skills * 100:.0f}%)",
            "Sub-Score (/10)": rank_res.nice_to_have_skills_score,
            "Weighted Points": nice_pts,
        },
        {
            "Component": f"Education & Certs ({w.education_and_certs * 100:.0f}%)",
            "Sub-Score (/10)": rank_res.education_and_certs_score,
            "Weighted Points": edu_pts,
        },
        {
            "Component": "Dealbreaker & Missing-Info Penalties",
            "Sub-Score (/10)": None,
            "Weighted Points": -round(rank_res.penalty_applied, 2),
        },
        {
            "Component": "Final Fit % (Clamped 0-100)",
            "Sub-Score (/10)": None,
            "Weighted Points": rank_res.fit_percentage,
        },
    ]


def build_talent_matrix_rows(
    result: ScreeningResult,
    blind_mode: bool = False,
) -> List[Dict[str, object]]:
    """Build per-candidate rows for the 2D Talent Quadrant and Tenure Inflation Audit."""
    rows: List[Dict[str, object]] = []
    for r in result.rankings:
        profile = result.profiles[r.candidate_id]
        match = result.matches[r.candidate_id]
        total_yrs = round(profile.total_overall_years_experience, 1)
        rel_yrs = round(match.verified_relevant_years_for_jd, 1)
        filtered_yrs = round(max(0.0, total_yrs - rel_yrs), 1)
        inflation_pct = round((filtered_yrs / total_yrs) * 100.0, 1) if total_yrs > 0 else 0.0

        rows.append(
            {
                "candidate_id": r.candidate_id,
                "Rank": r.rank,
                "Candidate": display_candidate_name(r.rank, r.full_name, blind_mode),
                "Fit %": r.fit_percentage,
                "Tier": r.tier,
                "Must-Have Score": r.must_have_skills_score,
                "Relevant Exp Score": r.relevant_experience_score,
                "Verified Relevant Years": rel_yrs,
                "Total Overall Years": total_yrs,
                "Filtered Non-Domain Years": filtered_yrs,
                "Non-Relevant Tenure %": inflation_pct,
                "Skill Recall %": round(r.skill_recall * 100.0, 1),
                "Skill Precision %": round(r.skill_precision * 100.0, 1),
                "Missing Flags Count": len(r.missing_info_flags),
            }
        )
    return rows


def build_skill_coverage_matrix(
    result: ScreeningResult,
    blind_mode: bool = False,
    include_nice_to_have: bool = False,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Build a Candidate x Skill status matrix ('Exact Match', 'Synonym Match', 'Missing')."""
    target_skills = list(result.jd.must_have_skills)
    if include_nice_to_have:
        for s in result.jd.nice_to_have_skills:
            if s not in target_skills:
                target_skills.append(s)

    rows: List[Dict[str, object]] = []
    for r in result.rankings:
        match = result.matches[r.candidate_id]
        matched_map: Dict[str, str] = {}
        for m in match.matched_must_have_skills + match.matched_nice_to_have_skills:
            if m.jd_skill.lower() == m.matched_resume_skill.lower():
                matched_map[m.jd_skill.lower()] = "Exact Match"
            else:
                matched_map[m.jd_skill.lower()] = "Synonym Match"

        row: Dict[str, object] = {
            "Candidate": f"#{r.rank} {display_candidate_name(r.rank, r.full_name, blind_mode)}",
            "Fit %": r.fit_percentage,
        }
        for skill in target_skills:
            row[skill] = matched_map.get(skill.lower(), "Missing")
        rows.append(row)

    return rows, target_skills


def find_complementary_pairs(
    result: ScreeningResult,
    blind_mode: bool = False,
    top_k: int = 3,
) -> List[Dict[str, object]]:
    """Find top candidate pairs maximizing combined must-have JD skill coverage."""
    must_skills = [s.strip() for s in result.jd.must_have_skills if s.strip()]
    if not must_skills or len(result.rankings) < 2:
        return []

    must_set_lower = {s.lower(): s for s in must_skills}
    cand_skill_sets: Dict[str, Set[str]] = {}
    cand_labels: Dict[str, str] = {}
    cand_fits: Dict[str, float] = {}

    for r in result.rankings:
        match = result.matches[r.candidate_id]
        cand_skill_sets[r.candidate_id] = {
            m.jd_skill.strip().lower() for m in match.matched_must_have_skills
        }
        cand_labels[r.candidate_id] = (
            f"#{r.rank} {display_candidate_name(r.rank, r.full_name, blind_mode)}"
        )
        cand_fits[r.candidate_id] = r.fit_percentage

    pair_scores = []
    for cid_a, cid_b in combinations([r.candidate_id for r in result.rankings], 2):
        union_skills = cand_skill_sets[cid_a] | cand_skill_sets[cid_b]
        covered = union_skills & set(must_set_lower.keys())
        coverage_pct = round((len(covered) / len(must_set_lower)) * 100.0, 1)
        avg_fit = round((cand_fits[cid_a] + cand_fits[cid_b]) / 2.0, 1)
        missing = [orig for low, orig in must_set_lower.items() if low not in covered]
        unique_gain = len(union_skills) - max(len(cand_skill_sets[cid_a]), len(cand_skill_sets[cid_b]))

        pair_scores.append(
            {
                "Candidate A": cand_labels[cid_a],
                "Candidate B": cand_labels[cid_b],
                "Combined Must-Have Coverage %": coverage_pct,
                "Covered Skills": f"{len(covered)}/{len(must_set_lower)}",
                "Synergy Gain (+Skills)": f"+{unique_gain}",
                "Avg Fit %": avg_fit,
                "Remaining Gaps": ", ".join(missing) if missing else "None (100% Covered)",
            }
        )

    pair_scores.sort(
        key=lambda row: (
            -float(row["Combined Must-Have Coverage %"]),
            -float(row["Avg Fit %"]),
        )
    )
    return pair_scores[:top_k]


# ---------------------------------------------------------------------------
# Feature 1: Candidate Sensitivity / "What-If Missing Skill" Simulator
# ---------------------------------------------------------------------------

def simulate_what_if_skills(
    result: ScreeningResult,
    candidate_id: str,
    added_skills: List[str],
) -> Dict[str, object]:
    """Simulate a candidate's new Fit %, Tier, and Rank if missing skills are verified."""
    rank_res = next(r for r in result.rankings if r.candidate_id == candidate_id)
    match = result.matches[candidate_id]
    jd = result.jd
    w = jd.weights.normalized()

    valid_missing = {s.lower(): s for s in match.missing_must_have_skills}
    newly_added = [valid_missing[s.lower()] for s in added_skills if s.lower() in valid_missing]
    # Deduplicate preserving order
    newly_added = list(dict.fromkeys(newly_added))

    total_must = len(jd.must_have_skills)
    if total_must > 0 and newly_added:
        per_skill_pts = 10.0 / total_must
        sim_must_score = round(min(10.0, rank_res.must_have_skills_score + per_skill_pts * len(newly_added)), 2)
        new_recall = round((len(match.matched_must_have_skills) + len(newly_added)) / total_must, 3)
    else:
        sim_must_score = rank_res.must_have_skills_score
        new_recall = rank_res.skill_recall

    sim_raw = round(
        max(
            0.0,
            min(
                100.0,
                10.0
                * (
                    w.must_have_skills * sim_must_score
                    + w.relevant_experience * rank_res.relevant_experience_score
                    + w.nice_to_have_skills * rank_res.nice_to_have_skills_score
                    + w.education_and_certs * rank_res.education_and_certs_score
                ),
            ),
        ),
        1,
    )
    sim_fit = round(max(0.0, min(100.0, sim_raw - rank_res.penalty_applied)), 1)

    if sim_fit >= 80.0:
        sim_tier = "Strong Fit"
    elif sim_fit >= 60.0:
        sim_tier = "Moderate Fit"
    else:
        sim_tier = "Weak Fit"

    # Exact same 4-tuple sort order as agents/ranker.py:
    # (-fit_percentage, -must_have_skills_score, -relevant_experience_score, candidate_id)
    cand_key = (
        -sim_fit,
        -sim_must_score,
        -rank_res.relevant_experience_score,
        candidate_id,
    )
    higher_count = sum(
        1
        for r in result.rankings
        if r.candidate_id != candidate_id
        and (-r.fit_percentage, -r.must_have_skills_score, -r.relevant_experience_score, r.candidate_id)
        < cand_key
    )
    sim_rank = higher_count + 1

    return {
        "added_skills": newly_added,
        "original_fit": rank_res.fit_percentage,
        "simulated_fit": sim_fit,
        "fit_delta": round(sim_fit - rank_res.fit_percentage, 1),
        "original_rank": rank_res.rank,
        "simulated_rank": sim_rank,
        "rank_improvement": rank_res.rank - sim_rank,
        "original_tier": rank_res.tier,
        "simulated_tier": sim_tier,
        "original_recall_pct": round(rank_res.skill_recall * 100.0, 1),
        "simulated_recall_pct": round(new_recall * 100.0, 1),
    }


def per_skill_sensitivity_table(
    result: ScreeningResult,
    candidate_id: str,
) -> List[Dict[str, object]]:
    """Compute marginal Fit % and Rank uplift for each individual missing must-have skill."""
    match = result.matches[candidate_id]
    rows: List[Dict[str, object]] = []
    for skill in match.missing_must_have_skills:
        sim = simulate_what_if_skills(result, candidate_id, [skill])
        rows.append(
            {
                "If Candidate Verifies": skill,
                "New Fit %": sim["simulated_fit"],
                "Fit Uplift": f"{sim['fit_delta']:+.1f}%",
                "Projected Rank": f"#{sim['simulated_rank']}",
                "Rank Shift": (
                    f"↑ +{sim['rank_improvement']}"
                    if int(sim["rank_improvement"]) > 0
                    else "—"
                ),
                "Projected Tier": sim["simulated_tier"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Feature 2: Resume Red-Flag & Authenticity Heuristic Checks
# ---------------------------------------------------------------------------

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_SYNONYM_HINTS = {
    "postgresql": ("postgres", "psql", "rds"),
    "kubernetes": ("k8s", "eks", "gke", "aks"),
    "javascript": ("js", "ecmascript"),
    "typescript": ("ts",),
    "ci/cd": ("github actions", "gitlab ci", "jenkins", "circleci", "ci/cd"),
    "pytest": ("py.test", "pytest"),
    "react": ("react.js", "reactjs", "react"),
    "vector databases": ("pinecone", "qdrant", "chroma", "faiss", "milvus", "weaviate"),
}


def _parse_month_index(raw_date: Optional[str], is_end: bool = False) -> Optional[int]:
    """Parse common resume date strings into integer months (year*12 + month)."""
    if not raw_date:
        return None
    s = raw_date.strip().lower()
    if any(tok in s for tok in ("present", "current", "now", "ongoing", "till date")):
        today = date.today()
        return today.year * 12 + today.month

    # Month YYYY (e.g., "Jan 2022", "September 2020")
    m1 = re.search(r"([a-z]+)\s*,?\s*(\d{4})", s)
    if m1 and m1.group(1) in _MONTH_MAP:
        return int(m1.group(2)) * 12 + _MONTH_MAP[m1.group(1)]

    # YYYY-MM or YYYY/MM
    m2 = re.search(r"(\d{4})[-/](\d{1,2})", s)
    if m2:
        yr, mo = int(m2.group(1)), max(1, min(12, int(m2.group(2))))
        return yr * 12 + mo

    # MM/YYYY or MM-YYYY
    m3 = re.search(r"(\d{1,2})[-/](\d{4})", s)
    if m3:
        mo, yr = max(1, min(12, int(m3.group(1)))), int(m3.group(2))
        return yr * 12 + mo

    # Bare YYYY
    m4 = re.search(r"\b(19\d{2}|20\d{2})\b", s)
    if m4:
        yr = int(m4.group(1))
        return yr * 12 + (12 if is_end else 1)

    return None


def _month_index_to_label(idx: int) -> str:
    yr, mo = divmod(idx - 1, 12)
    return f"{yr:04d}-{mo + 1:02d}"


def analyze_authenticity_and_timeline(profile: CandidateProfile) -> Dict[str, object]:
    """Run deterministic keyword-stuffing, overlap, and employment-gap checks."""
    # 1. Keyword-stuffing / unsubstantiated skills detector
    corpus_parts: List[str] = []
    for exp in profile.experience:
        corpus_parts.append(exp.title)
        corpus_parts.extend(exp.responsibilities)
    for proj in profile.projects:
        corpus_parts.append(proj.name)
        corpus_parts.append(proj.description)
        corpus_parts.extend(proj.technologies)
    corpus_parts.extend(profile.certifications)
    evidence_corpus = " \n ".join(corpus_parts).lower()

    substantiated_skills: List[str] = []
    unsubstantiated_skills: List[str] = []

    for skill in profile.skills:
        low = skill.strip().lower()
        if not low:
            continue
        # Strip parenthetical notes e.g. "AWS (EC2, S3)" -> check outer & inner tokens
        tokens = [t.strip() for t in re.split(r"[,/()]+", low) if len(t.strip()) >= 2]
        synonyms = _SYNONYM_HINTS.get(low, ())
        candidates = [low, *tokens, *synonyms]
        if any(tok in evidence_corpus for tok in candidates):
            substantiated_skills.append(skill)
        else:
            unsubstantiated_skills.append(skill)

    total_skills = len(substantiated_skills) + len(unsubstantiated_skills)
    substantiated_pct = (
        round((len(substantiated_skills) / total_skills) * 100.0, 1)
        if total_skills > 0
        else 100.0
    )

    # 2. Overlapping full-time roles & Employment Gap timeline
    parsed_roles = []
    timeline_rows: List[Dict[str, object]] = []
    for exp in profile.experience:
        s_idx = _parse_month_index(exp.start_date, is_end=False)
        e_idx = _parse_month_index(exp.end_date, is_end=True)
        if s_idx is not None and e_idx is not None and e_idx >= s_idx:
            parsed_roles.append((s_idx, e_idx, exp))
            timeline_rows.append(
                {
                    "Role": f"{exp.title} ({exp.company})",
                    "Start": _month_index_to_label(s_idx),
                    "End": _month_index_to_label(e_idx),
                    "Duration (Months)": max(1, e_idx - s_idx + 1),
                    "Domain": "Relevant" if exp.is_relevant_to_domain else "Non-Domain",
                    "_start_idx": s_idx,
                    "_end_idx": e_idx,
                }
            )

    overlap_flags: List[str] = []
    for i in range(len(parsed_roles)):
        s_a, e_a, exp_a = parsed_roles[i]
        for j in range(i + 1, len(parsed_roles)):
            s_b, e_b, exp_b = parsed_roles[j]
            overlap = min(e_a, e_b) - max(s_a, s_b)
            if overlap >= 2:
                overlap_flags.append(
                    f"Overlapping roles (~{overlap} mos): '{exp_a.title}' ({exp_a.company}) "
                    f"and '{exp_b.title}' ({exp_b.company})"
                )

    gap_flags: List[str] = []
    if len(parsed_roles) >= 2:
        sorted_roles = sorted(parsed_roles, key=lambda x: (x[0], x[1]))
        running_end = sorted_roles[0][1]
        for s_idx, e_idx, _exp in sorted_roles[1:]:
            gap = s_idx - running_end - 1
            if gap >= 4:
                gap_flags.append(
                    f"Employment gap of {gap} months between "
                    f"{_month_index_to_label(running_end)} and {_month_index_to_label(s_idx)}"
                )
            running_end = max(running_end, e_idx)

    return {
        "substantiated_skills": substantiated_skills,
        "unsubstantiated_skills": unsubstantiated_skills,
        "substantiated_skills_pct": substantiated_pct,
        "overlap_flags": overlap_flags,
        "gap_flags": gap_flags,
        "timeline_rows": timeline_rows,
    }
