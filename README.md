# Multi-Agent Resume Screening & Evaluation System

A production-grade, 4-agent Resume Screening & Evaluation System built with the **`google-genai`** SDK (`gemini-2.5-flash`), **Pydantic** structured outputs, deterministic Python weighted ranking, profile caching, and an interactive **Streamlit** dashboard.

---

## Architecture Overview

```mermaid
flowchart TD
    A["Resumes (PDF / DOCX / TXT)"] --> B["parsers.py (PyMuPDF + python-docx + SHA-256)"]
    B --> C{"ProfileCacheManager\n(.cache/profiles/*.json)"}
    C -- "Cache Miss" --> D["Agent 1: Extractor (agents/extractor.py)\ngemini-2.5-flash + Pydantic"]
    D --> C
    C -- "Cache Hit (Skips Agent 1)" --> E["Agent 2: Skill & JD Matcher (agents/matcher.py)\nPrecision + Synonym Recall + Evidence"]
    JD["Job Description / Live UI Overrides"] --> E
    E --> F["Agent 3: Deterministic Ranker (agents/ranker.py)\nWeighted Math + Penalties + Tiers + Rank Delta"]
    F --> G["Agent 4: Report Generator (agents/report_agent.py)\nHallucination-Free JSON & Markdown"]
    G --> H["Streamlit Dashboard (app.py) & CLI (run_cli.py)"]
```

### Agents & Guardrails

1. **Agent 1 — Resume Extraction Agent (`agents/extractor.py`)**
   - Extracts raw text via `pymupdf` (`.pdf`), `python-docx` (`.docx`), or plain text (`.txt`).
   - Outputs a strict `CandidateProfile` Pydantic schema (`full_name`, contact info, `total_relevant_years_experience`, `total_overall_years_experience`, explicit `skills`, `experience` with `is_relevant_to_domain`, `education`, `certifications`, `projects`, `missing_fields`, `extraction_warnings`).
   - **Zero-Hallucination & Caching:** Caches extracted JSONs in memory and on disk (`.cache/profiles/`) keyed by SHA-256 content hash. Changing job requirements never re-extracts resumes.
2. **Agent 2 — Job Requirement & Skill Matching Agent (`agents/matcher.py`)**
   - Matches `CandidateProfile` against `JobRequirements` for **Precision** (verbatim `evidence_quote` required from profile) and **Recall** (recognizes valid equivalents like `Postgres` -> `PostgreSQL`, `React.js` -> `React`, `AWS EC2/S3` -> `AWS`, `K8s` -> `Kubernetes`).
   - Separates irrelevant roles (retail, hospitality, sales, civil engineering) into `irrelevant_experience_notes` so they do not inflate relevant tenure.
   - Scores 4 sub-categories (`0.0–10.0`) and flags `missing_jd_criteria`.
3. **Agent 3 — Deterministic Ranking Agent (`agents/ranker.py`)**
   - Computes Fit % (`0.0%–100.0%`) in deterministic Python math (default weights: Must-Have Skills `45%`, Relevant Experience `30%`, Nice-to-Have Skills `15%`, Education/Certs `10%`, auto-normalized to 100%).
   - Applies explicit penalties for experience shortfalls, missing mandatory JD criteria, and critical missing resume fields.
   - Assigns Tiers (`Strong Fit >= 80%`, `Moderate Fit 60–79%`, `Weak Fit < 60%`) and tracks **Rank Delta** (`↑ +2`, `↓ -1`, `—`) across requirement changes.
4. **Agent 4 — Report Generation Agent (`agents/report_agent.py`)**
   - Produces grounded JSON + Markdown reports with `"Not Provided"` explicitly shown for missing fields, matched skill evidence quotes, relevant vs. irrelevant role audit, red flags checklist, and targeted interview questions.
5. **Rate-Limit Safety (`llm_client.py` & `pipeline.py`)**
   - Uses `asyncio.gather` capped by `asyncio.Semaphore(5)` plus exponential backoff with jitter on `429` / `RESOURCE_EXHAUSTED` errors.

---

## Setup Instructions

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Your `.env` File

The `GEMINI_API_KEY` is loaded **exclusively** from `.env` using `python-dotenv` (`config.py`), so swapping keys requires zero code changes.

```bash
# Windows PowerShell:
Copy-Item .env.example .env
# macOS/Linux:
# cp .env.example .env
```

Edit `.env` and set your key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Generate the 15-Resume Sample Benchmark Dataset

```bash
python generate_sample_data.py
```

This creates:
- `sample_data/jd_initial.txt` (Senior Backend Python & Cloud Engineer)
- `sample_data/jd_updated.txt` (Staff GenAI / RAG & Kubernetes Platform Engineer)
- `sample_data/resumes/` with **15 diverse resumes** (`.txt` and `.pdf`): 3 Strong-fit, 4 Moderate-fit (with synonyms & GenAI/K8s specialists), 3 Missing-information, 3 Heavy-irrelevant-experience, and 2 Mismatch resumes.

---

## Running the System

### Option A: Streamlit Interactive Dashboard

```bash
streamlit run app.py
```

The UI provides 4 streamlined tabs plus a **Blind Screening Mode** toggle in the sidebar:
1. **Upload & Screen:** Paste/upload a JD, extract structured requirements with Gemini (plus optional collapsed pre-run overrides), upload resumes or click **Load 15 Sample Resumes**, and run screening.
2. **Ranked Leaderboard & Live Reranker:** Interactive ranking table with Rank, Rank Delta (`Δ`), Fit % score, Skill Recall/Precision, Missing Info Flags, Tier badges, CSV/JSON export, and an integrated **Tune Requirements / Weights & Rerank** drawer (supporting both full cached Agent 2+3+4 reranking and **Instant Weight Recalculate** in `0` API calls) with live Before vs. After Rank Delta comparison.
3. **Individual Evaluation Reports:** Deterministic **Score Explainability Waterfall**, **Resume Authenticity & Career Timeline Audit** (keyword-stuffing/unsubstantiated skills detector, role overlap & gap flags), **What-If Missing Skill Sensitivity Simulator**, **On-Demand Feedback/Outreach Email Drafter** (`1` API call on click), side-by-side extracted `CandidateProfile` JSON vs. Agent 4 Markdown evaluation report, and one-click ZIP download of all reports.
4. **Decision Analytics & Head-to-Head:** Interactive **2D Candidate Talent Quadrant**, **Tenure Inflation Guardrail Audit** (verified relevant vs. filtered non-domain years), **Candidate × Skill Coverage Heatmap** (Exact vs. Synonym vs. Missing), **Complementary Pair Finder**, and a **Head-to-Head Comparison Arena**.

### Option B: CLI Runner

Run end-to-end screening + cached dynamic reranking demo on the 15 sample resumes:

```bash
python run_cli.py --use-sample
```

Or run on custom inputs:

```bash
python run_cli.py --jd path/to/jd.txt --resumes path/to/resumes_folder --rerank-jd path/to/new_jd.txt --output-dir outputs
```

### Option C: Unit Tests (No API Key Required)

```bash
pytest -v
```
