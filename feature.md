# Features

## Core Multi-Agent Pipeline
- **Agent 1 (Extractor):** Parses PDF/DOCX/TXT resumes into Pydantic profiles; flags missing fields & warnings.
- **Agent 2 (Matcher):** Precision/recall skill matching with synonyms, evidence quotes, and irrelevant-tenure isolation.
- **Agent 3 (Ranker):** Deterministic weighted Fit %, penalty rules, fit tiers, and rank deltas (`↑ +N` / `↓ -N`).
- **Agent 4 (Reporter):** Zero-hallucination JSON & Markdown reports marking missing fields as `Not Provided`.
- **JD Parser:** Extracts requirements from raw text, PDF, DOCX, or TXT.

## Performance & Security
- **Two-Tier Cache:** Memory + disk JSON profile cache (skips Agent 1 on reranks).
- **Rate-Limit Guardrails:** `Semaphore(5)`, shared 429 cooldown, `RetryInfo` backoff, automatic model fallback.
- **Exclusive `.env` Auth:** Reads `GEMINI_API_KEY` solely from `.env` via `python-dotenv`.

## SaaS Dashboard & Analytics
- **Live Reranker (Tab 2):** Preset JD shifts, requirement edits, and instant 0-API-call weight recalculation.
- **Blind Screening Mode:** One-click PII redaction across leaderboard, analytics, and reports.
- **Score Explainability:** Weighted category attribution & penalty breakdown chart.
- **Authenticity & Timeline Audit:** Keyword-stuffing detector, role overlap check, gap detector, career timeline.
- **What-If Skill Simulator:** Marginal and multi-skill Fit %, Tier, and Rank uplift preview.
- **On-Demand Email Drafter:** Grounded outreach, feedback, or rejection drafts (1 API call on click).
- **Decision Analytics (Tab 4):** 2D Talent Quadrant, Tenure Inflation Audit, Skill Heatmap, Complementary Pair Finder, Head-to-Head Arena.
- **Exports & CLI:** CSV, JSON, ZIP report bundles, 15-resume benchmark generator, and CLI runner.
