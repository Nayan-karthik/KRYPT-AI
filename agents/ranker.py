"""Agent 3: Deterministic Weighted Ranking Agent."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from models import (
    CandidateProfile,
    FitTier,
    JobRequirements,
    RankResult,
    SkillMatchResult,
)


def _compute_penalties(
    profile: CandidateProfile,
    match: SkillMatchResult,
    jd: JobRequirements,
) -> Tuple[float, List[str]]:
    """Compute explicit, deterministic penalties for dealbreakers and missing info."""
    total_penalty = 0.0
    reasons: List[str] = []

    # 1. Experience shortfall dealbreaker
    exp_shortfall_applied = False
    if jd.min_years_relevant_experience > 0:
        shortfall = jd.min_years_relevant_experience - match.verified_relevant_years_for_jd
        if shortfall > 0.5:
            ratio = min(1.0, shortfall / jd.min_years_relevant_experience)
            exp_penalty = round(min(12.0, ratio * 12.0), 1)
            if exp_penalty > 0:
                total_penalty += exp_penalty
                exp_shortfall_applied = True
                reasons.append(
                    f"-{exp_penalty:.1f}% experience shortfall "
                    f"({match.verified_relevant_years_for_jd:.1f} vs "
                    f"{jd.min_years_relevant_experience:.1f} yrs required)"
                )

    # 2. Other mandatory JD criteria missing
    other_criteria = [
        c
        for c in match.missing_jd_criteria
        if not (exp_shortfall_applied and ("relevant years" in c.lower() or "experience" in c.lower()))
    ]
    if other_criteria:
        criteria_penalty = round(min(10.0, 2.5 * len(other_criteria)), 1)
        total_penalty += criteria_penalty
        reasons.append(
            f"-{criteria_penalty:.1f}% missing mandatory JD criteria ({len(other_criteria)} item(s))"
        )

    # 3. Critical missing resume information
    missing_set = {f.strip().lower() for f in profile.missing_fields}
    info_penalty = 0.0
    info_details: List[str] = []

    if "email" in missing_set and "phone" in missing_set:
        info_penalty += 4.0
        info_details.append("no contact info")
    elif "email" in missing_set or "phone" in missing_set:
        info_penalty += 1.5
        info_details.append("partial contact info")

    if "work_experience" in missing_set or "employment_dates" in missing_set:
        info_penalty += 5.0
        info_details.append("missing work experience/dates")

    if "education" in missing_set:
        info_penalty += 3.0
        info_details.append("missing education")

    if "skills_section" in missing_set:
        info_penalty += 2.0
        info_details.append("missing skills section")

    info_penalty = round(min(10.0, info_penalty), 1)
    if info_penalty > 0:
        total_penalty += info_penalty
        reasons.append(f"-{info_penalty:.1f}% critical missing resume info ({', '.join(info_details)})")

    return round(total_penalty, 1), reasons


def _assign_tier(fit_percentage: float) -> FitTier:
    """Map fit percentage to standard hiring fit tier."""
    if fit_percentage >= 80.0:
        return "Strong Fit"
    if fit_percentage >= 60.0:
        return "Moderate Fit"
    return "Weak Fit"


def _format_rank_delta(
    candidate_id: str,
    new_rank: int,
    previous_rankings: Optional[Dict[str, int]],
) -> Tuple[Optional[int], Optional[int], str]:
    """Compute previous_rank, integer delta (positive = improved), and display badge."""
    if not previous_rankings:
        return None, None, "—"
    if candidate_id not in previous_rankings:
        return None, None, "NEW"
    prev_rank = previous_rankings[candidate_id]
    delta = prev_rank - new_rank
    if delta > 0:
        return prev_rank, delta, f"↑ +{delta}"
    if delta < 0:
        return prev_rank, delta, f"↓ {delta}"
    return prev_rank, 0, "—"


def rank_candidates(
    evaluations: List[Tuple[CandidateProfile, SkillMatchResult]],
    jd: JobRequirements,
    previous_rankings: Optional[Dict[str, int]] = None,
) -> List[RankResult]:
    """Deterministically score, penalize, sort, and rank all candidates."""
    weights = jd.weights.normalized()
    scored_rows: List[Tuple[CandidateProfile, SkillMatchResult, float, float, List[str], float]] = []

    for profile, match in evaluations:
        raw_weighted = 10.0 * (
            weights.must_have_skills * match.must_have_skills_score
            + weights.relevant_experience * match.relevant_experience_score
            + weights.nice_to_have_skills * match.nice_to_have_skills_score
            + weights.education_and_certs * match.education_and_certs_score
        )
        raw_weighted = round(max(0.0, min(100.0, raw_weighted)), 1)

        penalty, penalty_reasons = _compute_penalties(profile, match, jd)
        fit_percentage = round(max(0.0, min(100.0, raw_weighted - penalty)), 1)

        scored_rows.append(
            (profile, match, raw_weighted, penalty, penalty_reasons, fit_percentage)
        )

    # Sort descending by fit_percentage, then must-have score, then relevant exp score
    scored_rows.sort(
        key=lambda row: (
            -row[5],
            -row[1].must_have_skills_score,
            -row[1].relevant_experience_score,
            row[0].candidate_id,
        )
    )

    ranked_results: List[RankResult] = []
    for idx, (profile, match, raw_weighted, penalty, penalty_reasons, fit_pct) in enumerate(
        scored_rows, start=1
    ):
        prev_rank, delta, delta_display = _format_rank_delta(
            profile.candidate_id, idx, previous_rankings
        )
        ranked_results.append(
            RankResult(
                candidate_id=profile.candidate_id,
                full_name=profile.full_name,
                rank=idx,
                previous_rank=prev_rank,
                rank_delta=delta,
                rank_delta_display=delta_display,
                raw_weighted_score=raw_weighted,
                penalty_applied=penalty,
                penalty_reasons=penalty_reasons,
                fit_percentage=fit_pct,
                tier=_assign_tier(fit_pct),
                must_have_skills_score=match.must_have_skills_score,
                relevant_experience_score=match.relevant_experience_score,
                nice_to_have_skills_score=match.nice_to_have_skills_score,
                education_and_certs_score=match.education_and_certs_score,
                skill_precision=match.skill_precision,
                skill_recall=match.skill_recall,
                missing_info_flags=list(profile.missing_fields),
                missing_jd_criteria=list(match.missing_jd_criteria),
            )
        )

    return ranked_results
