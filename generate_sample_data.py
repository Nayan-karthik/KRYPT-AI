"""Benchmark & Sample Dataset Generator for Resume Screening Evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from config import SAMPLE_DATA_DIR, SAMPLE_RESUMES_DIR

JD_INITIAL = """Senior Backend Python & Cloud Engineer
Domain: Backend Systems & Cloud Infrastructure

About the Role:
We are hiring a Senior Backend Python & Cloud Engineer to design scalable microservices, data pipelines, and resilient cloud APIs.

Minimum Experience:
- 4+ years of relevant software engineering experience in backend Python development.

Must-Have Skills:
- Python
- FastAPI
- PostgreSQL
- Docker
- AWS
- REST APIs
- CI/CD
- pytest

Nice-to-Have Skills:
- Kubernetes
- Redis
- Terraform
- Kafka
- Microservices

Education & Certifications:
- Bachelor's degree in Computer Science, Software Engineering, or related technical field.
- AWS Certified Developer or Solutions Architect (preferred).
"""

JD_UPDATED = """Staff GenAI / RAG & Kubernetes Platform Engineer
Domain: Generative AI Systems & Cloud-Native Platforms

About the Role:
Our roadmap is shifting toward production Generative AI platforms. We need an engineer who can architect Retrieval-Augmented Generation (RAG) pipelines, manage vector databases, and deploy LLM services on Kubernetes.

Minimum Experience:
- 4+ years of relevant software/ML engineering experience.

Must-Have Skills:
- Python
- RAG
- Vector Databases
- Kubernetes
- LLM Integration
- Docker
- FastAPI
- AWS

Nice-to-Have Skills:
- LangChain
- PyTorch
- Terraform
- Prometheus
- PostgreSQL

Education & Certifications:
- Bachelor's or Master's degree in Computer Science, AI/ML, or related quantitative field.
- Certified Kubernetes Administrator (CKA) preferred.
"""

# 15 diverse sample resumes: (filename_stem, category_label, resume_text)
SAMPLE_RESUMES: List[Tuple[str, str, str]] = [
    # --- 3 STRONG-FIT CANDIDATES (90%+ on jd_initial) ---
    (
        "01_aarav_sharma_strong",
        "Strong Fit",
        """Aarav Sharma
Email: aarav.sharma@example.com | Phone: +1-415-555-0142 | Location: San Francisco, CA

SUMMARY
Senior Backend Engineer with 6 years of production experience building high-throughput Python services on AWS.

TECHNICAL SKILLS
Languages & Frameworks: Python, FastAPI, SQLAlchemy, pytest
Databases & Caching: PostgreSQL, Redis
Cloud & DevOps: AWS (EC2, S3, RDS, ECS), Docker, Kubernetes, Terraform, CI/CD (GitHub Actions)
Architecture: REST APIs, Microservices, Kafka

WORK EXPERIENCE
Senior Backend Engineer | CloudScale Payments | Jan 2022 - Present
- Architected FastAPI microservices serving 25M daily REST API requests with 99.98% uptime on AWS ECS and RDS PostgreSQL.
- Reduced API p95 latency by 42% by introducing Redis caching and PostgreSQL query optimization.
- Led Docker containerization, Terraform IaC modules, and automated pytest + GitHub Actions CI/CD pipelines.

Backend Software Engineer | FinGrid Analytics | Jun 2020 - Dec 2021
- Built event-driven Python ETL microservices consuming Kafka topics and writing to PostgreSQL.
- Wrote comprehensive pytest integration suites reaching 92% code coverage.

EDUCATION
B.S. in Computer Science | University of California, Davis | Graduated: 2020 | GPA: 3.8/4.0

CERTIFICATIONS
- AWS Certified Solutions Architect - Associate
""",
    ),
    (
        "02_elena_rostova_strong",
        "Strong Fit",
        """Elena Rostova
Email: elena.rostova@example.com | Phone: +1-206-555-0188 | Location: Seattle, WA

PROFESSIONAL SUMMARY
Backend & Cloud Platform Engineer with 5.5 years of experience designing Python REST APIs and AWS cloud infrastructure.

SKILLS
Python, FastAPI, PostgreSQL, Docker, AWS, REST APIs, CI/CD, pytest, Kubernetes, Redis, Terraform, Microservices

EXPERIENCE
Lead Backend Engineer | StreamPulse Systems | Mar 2023 - Present
- Built distributed Python and FastAPI microservices on AWS EKS (Kubernetes) and PostgreSQL.
- Automated multi-environment deployments using Docker, Terraform, and GitLab CI/CD pipelines.
- Enforced automated pytest regression suites blocking broken releases prior to production.

Software Engineer II | Nimbus Data Corp | Jul 2020 - Feb 2023
- Developed REST APIs in Python handling multi-tenant telemetry ingestion into PostgreSQL and Redis.
- Migrated legacy monolith components to Docker containers on AWS EC2/S3.

EDUCATION
M.S. in Computer Science | University of Washington | Graduated: 2020 | GPA: 3.9/4.0

CERTIFICATIONS
- AWS Certified Developer - Associate
- Certified Kubernetes Application Developer (CKAD)
""",
    ),
    (
        "03_marcus_chen_strong",
        "Strong Fit",
        """Marcus Chen
Email: marcus.chen@example.com | Phone: +1-512-555-0194 | Location: Austin, TX

SUMMARY
Cloud Backend Engineer with 5 years of experience delivering Python APIs, CI/CD automation, and AWS infrastructure.

SKILLS
Python, FastAPI, Django, PostgreSQL, Docker, AWS (Lambda, S3, EC2, RDS), REST APIs, CI/CD, pytest, Kafka, Microservices

EXPERIENCE
Senior Python Engineer | Vertex Logistics AI | Feb 2022 - Present
- Designed REST APIs using FastAPI backed by PostgreSQL and Kafka event streaming.
- Deployed containerized Python services via Docker and AWS ECS with Jenkins CI/CD pipelines.
- Implemented automated pytest test suites cutting production defects by 55%.

Backend Engineer | CoreLedger Tech | Aug 2020 - Jan 2022
- Built Python microservices and PostgreSQL schemas for financial reconciliation workflows.
- Integrated AWS S3 archival pipelines and automated CI/CD checks.

EDUCATION
B.Tech in Computer Science and Engineering | IIT Madras | Graduated: 2020 | GPA: 8.9/10

CERTIFICATIONS
- AWS Certified Solutions Architect - Associate
""",
    ),
    # --- 4 MODERATE-FIT CANDIDATES (partial matches, synonyms, or GenAI/K8s specialists) ---
    (
        "04_priya_nair_moderate_genai",
        "Moderate Fit (GenAI/K8s Specialist - Rerank Jumper)",
        """Priya Nair
Email: priya.nair@example.com | Phone: +1-650-555-0123 | Location: San Jose, CA

SUMMARY
AI Platform & Kubernetes Engineer with 5 years of experience building production RAG pipelines and LLM infrastructure.

SKILLS
Python, FastAPI, RAG, Vector Databases (Pinecone, Qdrant), LLM Integration (OpenAI, Gemini), LangChain, PyTorch, Kubernetes (K8s), Docker, AWS EC2/S3, Postgres, Terraform

EXPERIENCE
Senior AI Infrastructure Engineer | PromptForge Labs | Apr 2023 - Present
- Architected end-to-end RAG pipelines using LangChain, Qdrant vector databases, and Python FastAPI microservices.
- Deployed multi-GPU LLM inference and retrieval services on AWS EKS (Kubernetes) using Docker and Terraform.
- Integrated Postgres metadata stores with semantic search layers.

ML Systems Engineer | DataSense AI | Jul 2020 - Mar 2023
- Built PyTorch embedding services and LLM Integration APIs containerized with Docker on Kubernetes.
- Managed AWS S3 model artifact registries and automated deployment scripts.

EDUCATION
M.S. in Artificial Intelligence | Stanford University | Graduated: 2020 | GPA: 3.85/4.0

CERTIFICATIONS
- Certified Kubernetes Administrator (CKA)
""",
    ),
    (
        "05_daniel_okafor_moderate_synonyms",
        "Moderate Fit (Synonym Skills)",
        """Daniel Okafor
Email: daniel.okafor@example.com | Phone: +1-312-555-0167 | Location: Chicago, IL

SUMMARY
Full-Stack & Cloud Engineer with 4.5 years of experience using Python, React.js, Postgres, and AWS EC2/S3.

SKILLS
Python, Flask, React.js, Postgres, AWS EC2/S3, Docker, REST APIs, GitHub Actions, PyTest, Redis

EXPERIENCE
Software Engineer | Orbit Commerce | May 2022 - Present
- Developed backend REST APIs in Python (Flask) connected to Postgres and Redis.
- Containerized backend workers in Docker and deployed to AWS EC2/S3 with GitHub Actions CI workflows.
- Built customer dashboards using React.js and maintained PyTest unit tests.

Junior Software Engineer | Midwest Tech Solutions | Sep 2020 - Apr 2022
- Assisted with Python backend scripts, Postgres migrations, and REST API debugging.

EDUCATION
B.S. in Software Engineering | University of Illinois Urbana-Champaign | Graduated: 2020
""",
    ),
    (
        "06_sofia_mendez_moderate_k8s",
        "Moderate Fit (DevOps & GenAI)",
        """Sofia Mendez
Email: sofia.mendez@example.com | Phone: +1-617-555-0115 | Location: Boston, MA

SUMMARY
Platform Engineer with 4 years of experience in Kubernetes, RAG tooling, Docker, and cloud observability.

SKILLS
Python, Kubernetes, Docker, RAG, Vector Databases (Chroma, FAISS), LLM Integration, FastAPI, AWS, Terraform, Prometheus, Postgres

EXPERIENCE
Cloud & AI Platform Engineer | Beacon Health AI | Jun 2022 - Present
- Built internal RAG clinical search services using FastAPI, FAISS vector databases, and LLM Integration on Kubernetes.
- Managed AWS EKS clusters with Terraform, Docker, and Prometheus monitoring.

DevOps Engineer | Harbor Cloud | Jul 2021 - May 2022
- Built Kubernetes deployment manifests, Docker images, and Python automation tooling on AWS.

EDUCATION
B.S. in Computer Engineering | Boston University | Graduated: 2021

CERTIFICATIONS
- Certified Kubernetes Administrator (CKA)
""",
    ),
    (
        "07_liam_gallagher_moderate_junior",
        "Moderate Fit (Junior Backend)",
        """Liam Gallagher
Email: liam.g@example.com | Phone: +1-303-555-0171 | Location: Denver, CO

SUMMARY
Backend Developer with 2.5 years of experience in Python, PostgreSQL, and REST APIs.

SKILLS
Python, FastAPI, PostgreSQL, REST APIs, Git, Linux, pytest, React.js

EXPERIENCE
Backend Developer | PeakMetrics | Jun 2023 - Present
- Implemented FastAPI endpoints and PostgreSQL queries for SaaS analytics dashboards.
- Wrote pytest unit tests for billing and authentication APIs.

Software Engineering Intern | FrontRange Digital | Jan 2023 - May 2023
- Built internal Python CLI utilities and React.js admin forms.

EDUCATION
B.S. in Computer Science | University of Colorado Boulder | Graduated: 2023 | GPA: 3.6/4.0
""",
    ),
    # --- 3 CANDIDATES WITH MISSING INFORMATION ---
    (
        "08_no_contact_missing_info",
        "Missing Information (No Contact Info)",
        """Jordan Taylor

SUMMARY
Backend Engineer experienced with Python, FastAPI, PostgreSQL, Docker, AWS, and pytest.

SKILLS
Python, FastAPI, PostgreSQL, Docker, AWS, REST APIs, CI/CD, pytest, Redis

EXPERIENCE
Senior Backend Developer | AlphaCloud Inc | Jan 2021 - Present
- Built high-volume FastAPI services and PostgreSQL data layers on AWS ECS.
- Configured Docker builds, GitHub Actions CI/CD, and automated pytest pipelines.

Backend Developer | BetaSoft | Jun 2019 - Dec 2020
- Developed Python REST APIs and background job queues with Redis.

EDUCATION
B.S. in Computer Science | State University | Graduated: 2019
""",
    ),
    (
        "09_no_dates_no_edu_missing_info",
        "Missing Information (No Dates & No Education)",
        """Samira Patel
Email: samira.patel@example.com | Phone: +1-408-555-0133

SUMMARY
Cloud Software Engineer focusing on Python backend APIs and Kubernetes deployments.

SKILLS
Python, FastAPI, Docker, Kubernetes, AWS, PostgreSQL, REST APIs

EXPERIENCE
Backend Engineer | Horizon Tech
- Developed FastAPI REST APIs and managed PostgreSQL databases.
- Deployed microservices with Docker and Kubernetes on AWS.

Software Developer | Pulse Labs
- Maintained Python data ingestion scripts and API integrations.
""",
    ),
    (
        "10_no_skills_section_missing_info",
        "Missing Information (No Skills Section & Incomplete Education)",
        """Kevin Brooks
Email: kevin.brooks@example.com

EXPERIENCE
Software Engineer | RedRiver Systems | Mar 2021 - Aug 2024
- Built Python scripts to automate AWS S3 file transfers and queried Postgres tables.
- Maintained REST endpoints and ran pytest checks locally before code reviews.

EDUCATION
Computer Science coursework at Community College (degree and graduation year not listed)
""",
    ),
    # --- 3 CANDIDATES WITH HEAVY IRRELEVANT EXPERIENCE ---
    (
        "11_hospitality_bootcamp_irrelevant",
        "Heavy Irrelevant Experience (6 yrs Hospitality + Bootcamp)",
        """Monica Alvarez
Email: monica.alvarez@example.com | Phone: +1-305-555-0155 | Location: Miami, FL

SUMMARY
Dedicated professional transitioning into software after 6 years in hospitality management and a 12-week Python coding bootcamp.

SKILLS
Python, Flask, HTML, CSS, SQLite, Customer Service, POS Systems, Staff Scheduling, Inventory Management

EXPERIENCE
Python Software Engineering Fellow (Bootcamp) | CodeBridge Academy | Jun 2025 - Sep 2025 (4 months)
- Completed capstone REST API project in Python/Flask with SQLite.

Hotel Operations Manager | Sunset Bay Resort | Jan 2021 - May 2025 (4.4 years)
- Supervised 35 front-desk and housekeeping staff, managed guest escalations, and coordinated vendor contracts.

Restaurant Shift Supervisor | Oceanfront Grill | Feb 2019 - Dec 2020 (1.9 years)
- Oversaw dining room operations, cash register reconciliation, and weekly food inventory.

EDUCATION
B.A. in Hospitality Management | Florida International University | Graduated: 2018
""",
    ),
    (
        "12_sales_retail_irrelevant",
        "Heavy Irrelevant Experience (6.5 yrs B2B Sales + Brief Course)",
        """Tyler Grant
Email: tyler.grant@example.com | Phone: +1-404-555-0177 | Location: Atlanta, GA

SUMMARY
Quota-crushing B2B sales executive with 6.5 years in enterprise SaaS sales and recent self-study in Python automation.

SKILLS
Salesforce CRM, Cold Calling, Pipeline Management, Negotiation, Python (basics), Pandas, Excel

EXPERIENCE
Junior Automation Analyst | Metro Freight Brokers | Jul 2025 - Dec 2025 (6 months)
- Wrote basic Python scripts to clean CSV spreadsheets exported from Salesforce.

Senior Account Executive | Apex Retail POS | Mar 2021 - Jun 2025 (4.3 years)
- Closed $2.4M ARR in retail point-of-sale subscriptions across regional store chains.

Inside Sales Representative | ClearView Telecom | Jan 2019 - Feb 2021 (2.2 years)
- Conducted 80+ outbound cold calls daily and managed CRM follow-ups.

EDUCATION
B.B.A. in Marketing | Georgia State University | Graduated: 2018
""",
    ),
    (
        "13_civil_eng_irrelevant",
        "Heavy Irrelevant Experience (7 yrs Civil Engineering + Short Internship)",
        """Rohan Kulkarni
Email: rohan.kulkarni@example.com | Phone: +1-713-555-0162 | Location: Houston, TX

SUMMARY
Licensed Civil Engineer with 7 years in structural bridge inspection and a 3-month Python data internship.

SKILLS
AutoCAD, Civil 3D, Structural Analysis, Concrete Testing, Python, Git, SQL

EXPERIENCE
Python Data Engineering Intern | GeoMetric Labs | Sep 2025 - Nov 2025 (3 months)
- Assisted senior engineers with Python data parsing scripts and SQL lookups.

Senior Structural Civil Engineer | GulfBridge Infrastructure | Apr 2021 - Aug 2025 (4.4 years)
- Performed bridge load calculations, AutoCAD blueprints, and municipal permit filings.

Site Civil Engineer | MetroRail Contractors | Jul 2018 - Mar 2021 (2.7 years)
- Supervised concrete pouring, rebar inspections, and contractor safety compliance.

EDUCATION
B.E. in Civil Engineering | Pune Institute of Technology | Graduated: 2018
""",
    ),
    # --- 2 COMPLETE MISMATCH / LOW-FIT CANDIDATES ---
    (
        "14_graphic_designer_mismatch",
        "Complete Mismatch (Graphic Designer)",
        """Chloe Bennett
Email: chloe.bennett@example.com | Phone: +1-212-555-0148 | Location: New York, NY

SUMMARY
Creative Graphic & Brand Designer with 5 years of experience in print, typography, and digital marketing campaigns.

SKILLS
Adobe Photoshop, Adobe Illustrator, InDesign, Figma, Brand Identity, Typography, Print Layout

EXPERIENCE
Senior Graphic Designer | Velvet Media Agency | Mar 2022 - Present
- Designed magazine layouts, packaging, and social media graphics for lifestyle brands.

Graphic Designer | Studio Nord | Jun 2020 - Feb 2022
- Produced logos, brochures, and trade-show banners in Illustrator and InDesign.

EDUCATION
B.F.A. in Graphic Design | School of Visual Arts | Graduated: 2020
""",
    ),
    (
        "15_retail_manager_mismatch",
        "Complete Mismatch (Retail Store Manager)",
        """Brandon Morales
Email: brandon.morales@example.com | Phone: +1-602-555-0190 | Location: Phoenix, AZ

SUMMARY
Results-oriented Retail Store Manager with 6 years of experience in merchandising, loss prevention, and store P&L.

SKILLS
Retail Operations, Visual Merchandising, Loss Prevention, Payroll, Customer Service, Microsoft Word

EXPERIENCE
Store Manager | Sunbelt Apparel Co. | Feb 2021 - Present
- Directed daily operations for a $4.5M/year retail location with 28 sales associates.

Assistant Store Manager | Desert Footwear | May 2019 - Jan 2021
- Managed inventory receiving, shift rosters, and seasonal floor resets.

EDUCATION
Associate Degree in Business Administration | Maricopa Community College | Graduated: 2019
""",
    ),
]


def _write_pdf_from_text(text: str, pdf_path: Path) -> None:
    """Render plain resume text into a clean multi-page PDF using PyMuPDF."""
    import fitz

    doc = fitz.open()
    page_width, page_height = 612, 792  # US Letter
    margin = 50
    usable_width = page_width - 2 * margin
    usable_height = page_height - 2 * margin
    font_size = 10.0
    line_height = 14.0
    max_lines_per_page = int(usable_height // line_height)

    # Wrap long lines cleanly so nothing clips horizontally
    wrapped_lines: List[str] = []
    max_chars = 88
    for raw_line in text.splitlines():
        if len(raw_line) <= max_chars:
            wrapped_lines.append(raw_line)
        else:
            words = raw_line.split(" ")
            current = ""
            for word in words:
                candidate = f"{current} {word}".strip()
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        wrapped_lines.append(current)
                    current = word
            if current:
                wrapped_lines.append(current)

    for start in range(0, max(1, len(wrapped_lines)), max_lines_per_page):
        chunk = "\n".join(wrapped_lines[start : start + max_lines_per_page])
        page = doc.new_page(width=page_width, height=page_height)
        rect = fitz.Rect(margin, margin, page_width - margin, page_height - margin)
        page.insert_textbox(
            rect,
            chunk,
            fontsize=font_size,
            fontname="helv",
            color=(0.1, 0.1, 0.1),
        )

    doc.save(str(pdf_path))
    doc.close()


def generate_all(create_pdfs: bool = True) -> Dict[str, object]:
    """Generate JDs and all 15 sample resumes (.txt and optionally .pdf)."""
    SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_RESUMES_DIR.mkdir(parents=True, exist_ok=True)

    jd_initial_path = SAMPLE_DATA_DIR / "jd_initial.txt"
    jd_updated_path = SAMPLE_DATA_DIR / "jd_updated.txt"
    jd_initial_path.write_text(JD_INITIAL.strip() + "\n", encoding="utf-8")
    jd_updated_path.write_text(JD_UPDATED.strip() + "\n", encoding="utf-8")

    pdf_enabled = create_pdfs
    if pdf_enabled:
        try:
            import fitz  # noqa: F401
        except ImportError:
            pdf_enabled = False

    generated_txt: List[Path] = []
    generated_pdf: List[Path] = []

    for stem, _category, content in SAMPLE_RESUMES:
        txt_path = SAMPLE_RESUMES_DIR / f"{stem}.txt"
        txt_path.write_text(content.strip() + "\n", encoding="utf-8")
        generated_txt.append(txt_path)

        if pdf_enabled:
            pdf_path = SAMPLE_RESUMES_DIR / f"{stem}.pdf"
            _write_pdf_from_text(content.strip(), pdf_path)
            generated_pdf.append(pdf_path)

    return {
        "jd_initial": str(jd_initial_path),
        "jd_updated": str(jd_updated_path),
        "txt_count": len(generated_txt),
        "pdf_count": len(generated_pdf),
        "pdf_enabled": pdf_enabled,
    }


if __name__ == "__main__":
    summary = generate_all(create_pdfs=True)
    print(f"Generated JD initial: {summary['jd_initial']}")
    print(f"Generated JD updated: {summary['jd_updated']}")
    print(f"Generated {summary['txt_count']} .txt resumes in {SAMPLE_RESUMES_DIR}")
    if summary["pdf_enabled"]:
        print(f"Generated {summary['pdf_count']} .pdf resumes in {SAMPLE_RESUMES_DIR}")
    else:
        print("PyMuPDF (fitz) not installed yet — skipped .pdf generation (run after pip install -r requirements.txt).")
