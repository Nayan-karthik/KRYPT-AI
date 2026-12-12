"""Multi-agent orchestration pipeline using asyncio.gather and Semaphore(5)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from agents.extractor import extract_candidate_profile, extract_job_requirements
from agents.matcher import match_candidate_to_jd
from agents.ranker import rank_candidates
from agents.report_agent import (
    generate_candidate_email,
    generate_evaluation_report,
    render_markdown_report,
)
from cache_manager import ProfileCacheManager
from config import MAX_CONCURRENT_REQUESTS, MODEL_NAME
from llm_client import GeminiStructuredClient
from models import (
    CandidateEmailDraft,
    CandidateProfile,
    CategoryWeights,
    EvaluationReport,
    JobRequirements,
    RankResult,
    SkillMatchResult,
)
from parsers import ResumeDocument

ProgressCallback = Optional[Callable[[str, float], None]]


@dataclass
class ScreeningResult:
    """Complete output of a full or reranked screening run."""

    jd: JobRequirements
    profiles: Dict[str, CandidateProfile]
    matches: Dict[str, SkillMatchResult]
    rankings: List[RankResult]
    reports: Dict[str, EvaluationReport]
    cache_hits: int
    cache_misses: int
    elapsed_seconds: float

    def rank_map(self) -> Dict[str, int]:
        """Return {candidate_id: rank} mapping for Rank Delta tracking."""
        return {r.candidate_id: r.rank for r in self.rankings}


class ScreeningPipeline:
    """Orchestrates Agent 1 -> Agent 2 -> Agent 3 -> Agent 4 with caching and concurrency."""

    def __init__(
        self,
        cache_manager: Optional[ProfileCacheManager] = None,
        model_name: str = MODEL_NAME,
        max_concurrency: int = MAX_CONCURRENT_REQUESTS,
    ) -> None:
        self.cache = cache_manager or ProfileCacheManager()
        self.model_name = model_name
        self.max_concurrency = max_concurrency

    def _new_client(self) -> GeminiStructuredClient:
        """Create a fresh GenAI client bound to the active event loop and latest .env key."""
        return GeminiStructuredClient(
            model_name=self.model_name,
            max_concurrency=self.max_concurrency,
        )

    @staticmethod
    def _notify(callback: ProgressCallback, message: str, progress: float) -> None:
        if callback is not None:
            callback(message, max(0.0, min(1.0, progress)))

    async def parse_jd_async(self, jd_text: str) -> JobRequirements:
        """Extract structured JobRequirements from raw JD text."""
        llm = self._new_client()
        try:
            result = await extract_job_requirements(jd_text, llm)
            self.model_name = llm.active_model
            return result
        finally:
            await llm.aclose()

    def parse_jd(self, jd_text: str) -> JobRequirements:
        """Synchronous wrapper for parse_jd_async."""
        return asyncio.run(self.parse_jd_async(jd_text))

    async def extract_profiles_async(
        self,
        documents: List[ResumeDocument],
        llm: Optional[GeminiStructuredClient] = None,
    ) -> Tuple[List[CandidateProfile], int, int]:
        """Run Agent 1 in parallel (respecting cache and Semaphore(5))."""
        client = llm or self._new_client()
        tasks = [
            extract_candidate_profile(doc, client, cache=self.cache)
            for doc in documents
        ]
        results = await asyncio.gather(*tasks)

        # Deduplicate by candidate_id in case identical resumes were uploaded twice
        profiles_by_id: Dict[str, CandidateProfile] = {}
        hits = 0
        misses = 0
        for profile, was_hit in results:
            if was_hit:
                hits += 1
            else:
                misses += 1
            profiles_by_id[profile.candidate_id] = profile

        return list(profiles_by_id.values()), hits, misses

    async def _evaluate_from_profiles(
        self,
        profiles: List[CandidateProfile],
        jd: JobRequirements,
        llm: GeminiStructuredClient,
        previous_rankings: Optional[Dict[str, int]],
        cache_hits: int,
        cache_misses: int,
        start_time: float,
        on_progress: ProgressCallback = None,
    ) -> ScreeningResult:
        """Run Agent 2 -> Agent 3 -> Agent 4 from already-extracted profiles."""
        self._notify(
            on_progress,
            f"Agent 2: Matching {len(profiles)} candidate profiles against JD requirements...",
            0.35,
        )
        match_tasks = [match_candidate_to_jd(profile, jd, llm) for profile in profiles]
        match_list: List[SkillMatchResult] = await asyncio.gather(*match_tasks)
        matches_by_id = {m.candidate_id: m for m in match_list}
        profiles_by_id = {p.candidate_id: p for p in profiles}

        self._notify(
            on_progress,
            "Agent 3: Computing deterministic weighted scores, penalties, and rankings...",
            0.65,
        )
        evaluations = [(p, matches_by_id[p.candidate_id]) for p in profiles]
        rankings = rank_candidates(evaluations, jd, previous_rankings=previous_rankings)
        rank_by_id = {r.candidate_id: r for r in rankings}

        self._notify(
            on_progress,
            f"Agent 4: Generating hallucination-free evaluation reports for {len(rankings)} candidates...",
            0.75,
        )
        report_tasks = [
            generate_evaluation_report(
                profiles_by_id[r.candidate_id],
                matches_by_id[r.candidate_id],
                rank_by_id[r.candidate_id],
                jd,
                llm,
            )
            for r in rankings
        ]
        report_list: List[EvaluationReport] = await asyncio.gather(*report_tasks)
        reports_by_id = {rep.candidate_id: rep for rep in report_list}

        elapsed = round(time.perf_counter() - start_time, 2)
        self._notify(on_progress, f"Screening complete in {elapsed:.1f}s.", 1.0)

        return ScreeningResult(
            jd=jd,
            profiles=profiles_by_id,
            matches=matches_by_id,
            rankings=rankings,
            reports=reports_by_id,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            elapsed_seconds=elapsed,
        )

    async def screen_async(
        self,
        documents: List[ResumeDocument],
        jd: JobRequirements,
        previous_rankings: Optional[Dict[str, int]] = None,
        on_progress: ProgressCallback = None,
    ) -> ScreeningResult:
        """Execute full 4-agent pipeline over resume documents (with Agent 1 caching)."""
        if not documents:
            raise ValueError("No resume documents provided for screening.")

        start_time = time.perf_counter()
        llm = self._new_client()
        try:
            self._notify(
                on_progress,
                f"Agent 1: Extracting/loading cached profiles for {len(documents)} resumes...",
                0.10,
            )
            profiles, hits, misses = await self.extract_profiles_async(documents, llm=llm)

            result = await self._evaluate_from_profiles(
                profiles=profiles,
                jd=jd,
                llm=llm,
                previous_rankings=previous_rankings,
                cache_hits=hits,
                cache_misses=misses,
                start_time=start_time,
                on_progress=on_progress,
            )
            self.model_name = llm.active_model
            return result
        finally:
            await llm.aclose()

    def screen(
        self,
        documents: List[ResumeDocument],
        jd: JobRequirements,
        previous_rankings: Optional[Dict[str, int]] = None,
        on_progress: ProgressCallback = None,
    ) -> ScreeningResult:
        """Synchronous wrapper for screen_async."""
        return asyncio.run(
            self.screen_async(
                documents=documents,
                jd=jd,
                previous_rankings=previous_rankings,
                on_progress=on_progress,
            )
        )

    async def rerank_async(
        self,
        profiles: List[CandidateProfile],
        jd: JobRequirements,
        previous_rankings: Optional[Dict[str, int]] = None,
        on_progress: ProgressCallback = None,
    ) -> ScreeningResult:
        """Re-run Agent 2, Agent 3, and Agent 4 using cached CandidateProfiles (skips Agent 1)."""
        if not profiles:
            raise ValueError("No cached candidate profiles available to rerank.")

        start_time = time.perf_counter()
        llm = self._new_client()
        try:
            self._notify(
                on_progress,
                f"Skipped Agent 1 (using {len(profiles)} cached candidate profiles).",
                0.30,
            )
            result = await self._evaluate_from_profiles(
                profiles=profiles,
                jd=jd,
                llm=llm,
                previous_rankings=previous_rankings,
                cache_hits=len(profiles),
                cache_misses=0,
                start_time=start_time,
                on_progress=on_progress,
            )
            self.model_name = llm.active_model
            return result
        finally:
            await llm.aclose()

    def rerank(
        self,
        profiles: List[CandidateProfile],
        jd: JobRequirements,
        previous_rankings: Optional[Dict[str, int]] = None,
        on_progress: ProgressCallback = None,
    ) -> ScreeningResult:
        """Synchronous wrapper for rerank_async."""
        return asyncio.run(
            self.rerank_async(
                profiles=profiles,
                jd=jd,
                previous_rankings=previous_rankings,
                on_progress=on_progress,
            )
        )

    def reweight_only(
        self,
        previous_result: ScreeningResult,
        updated_weights: "CategoryWeights",
    ) -> ScreeningResult:
        """Instantly recompute Agent 3 rankings & update reports with ZERO LLM API calls."""
        start_time = time.perf_counter()
        updated_jd = previous_result.jd.model_copy(update={"weights": updated_weights.normalized()})
        evaluations = [
            (previous_result.profiles[cid], previous_result.matches[cid])
            for cid in previous_result.profiles
        ]
        rankings = rank_candidates(
            evaluations,
            updated_jd,
            previous_rankings=previous_result.rank_map(),
        )
        updated_reports: Dict[str, EvaluationReport] = {}
        for r in rankings:
            old_rep = previous_result.reports[r.candidate_id]
            new_rep = old_rep.model_copy(
                update={
                    "rank": r.rank,
                    "fit_percentage": r.fit_percentage,
                    "tier": r.tier,
                }
            )
            new_rep.markdown_report = render_markdown_report(
                new_rep, previous_result.matches[r.candidate_id], updated_jd
            )
            updated_reports[r.candidate_id] = new_rep

        return ScreeningResult(
            jd=updated_jd,
            profiles=previous_result.profiles,
            matches=previous_result.matches,
            rankings=rankings,
            reports=updated_reports,
            cache_hits=len(previous_result.profiles),
            cache_misses=0,
            elapsed_seconds=round(time.perf_counter() - start_time, 4),
        )

    async def draft_candidate_email_async(
        self,
        profile: CandidateProfile,
        match: SkillMatchResult,
        rank: RankResult,
        jd: JobRequirements,
        email_mode: str = "Auto",
    ) -> CandidateEmailDraft:
        """Generate an on-demand email draft for one candidate (1 API call)."""
        llm = self._new_client()
        try:
            draft = await generate_candidate_email(
                profile=profile,
                match=match,
                rank=rank,
                jd=jd,
                llm=llm,
                email_mode=email_mode,
            )
            self.model_name = llm.active_model
            return draft
        finally:
            await llm.aclose()

    def draft_candidate_email(
        self,
        profile: CandidateProfile,
        match: SkillMatchResult,
        rank: RankResult,
        jd: JobRequirements,
        email_mode: str = "Auto",
    ) -> CandidateEmailDraft:
        """Synchronous wrapper for draft_candidate_email_async."""
        return asyncio.run(
            self.draft_candidate_email_async(
                profile=profile,
                match=match,
                rank=rank,
                jd=jd,
                email_mode=email_mode,
            )
        )
