# 🧩 TalentLens | Intelligent AI Resume Screening & Analytics Platform

TalentLens is a production-grade, white-themed HR technology SaaS platform designed to automate resume screening, candidate ranking, multi-candidate competency comparison, and targeted technical interview preparation.

Built with **Python**, **Streamlit**, **PyMuPDF**, **scikit-learn**, and **Plotly**, TalentLens uses a **verifiable, deterministic, and explainable** evaluation pipeline combining rule-based skill extraction with TF-IDF contextual cosine similarity.

---

## 📑 Table of Contents
1. [Core Features](#-core-features)
2. [Architecture & Frontend-Backend Integration](#-architecture--frontend-backend-integration)
3. [Resume Screening Workflow](#-resume-screening-workflow)
4. [Mathematical Formulation & Scoring Mechanics](#-mathematical-formulation--scoring-mechanics)
5. [Project Structure](#-project-structure)
6. [Local Installation & Running](#-local-installation--running)
7. [Cloud Deployment Guide (Streamlit Cloud & Render)](#-cloud-deployment-guide)
8. [Automated Test Suite](#-automated-test-suite)
9. [Comprehensive Viva Voce Q&A](#-comprehensive-viva-voce-qa)
10. [Limitations & Ethical AI Statement](#-limitations--ethical-ai-statement)

---

## 🌟 Core Features

### 1. Multi-Candidate Radar Comparison (Feature A)
- Select 2 to 3 candidates simultaneously from a multi-select dropdown.
- Renders an interactive **Plotly Radar/Spider Chart** evaluating candidates across 4 dimensions: *Overall Score*, *Exact Skill Match*, *Context Relevance (TF-IDF)*, and *Technical Breadth*.
- Displays a side-by-side competency matrix highlighting overlapping strengths and relative gaps.

### 2. Resume Skill Highlighting & Context Heatmap (Feature B)
- In the Candidate Inspection tab, view parsed resume text with **soft blue highlight badges (`<mark>`)** on every matched skill.
- Eliminates guesswork by allowing recruiters to see exactly where and in what context skills appear in the resume.
- Shows matched skills (emerald badges) and missing skills (coral badges) clearly separated.

### 3. Non-Hallucinated Experience & Seniority Extraction (Feature C)
- Analyzes candidate text for explicit years of experience (e.g. `5+ years`, `3 yrs exp`) and seniority indicators (`Intern`, `Junior`, `Mid-Level`, `Senior`, `Lead / Principal`).
- Adheres to responsible AI principles: **never fabricates or guesses unmentioned experience**. If not explicitly found, displays *"Not explicitly stated"*.

### 4. AI-Assisted Interview Question Generator (Feature D)
- Generates 4 to 5 tailored technical interview questions for each candidate:
  - **Core Strength Verification**: Technical deep-dives into their top matched skills (e.g., memory management in Python, indexing in SQL, overfitting prevention in ML).
  - **Skill Gap Exploration**: Tactful questions investigating missing skills and learning agility.
  - **Architecture & System Delivery**: Best practice evaluation on code reviews, testing, and CI/CD.
  - Includes **Evaluation Guides** for the hiring manager on what to listen for.
- **100% offline and deterministic**—requires zero external paid APIs, guarantees zero latency, and protects candidate data privacy.

### 5. One-Click Demo Mode (Feature E)
- A dedicated **"⚡ Load 6 Demo Candidates"** button in the sidebar and main workflow loads built-in benchmark resumes (`sample_resumes/`) in 1 click.
- Allows professors, recruiters, and reviewers to test and evaluate the entire pipeline immediately without searching for PDF files.

### 6. Professional Plotly Analytics Suite
- **Score Ranking Bar Chart**: Color-coded horizontal bar chart with percentage labels.
- **Recommendation Donut Chart**: Proportional breakdown of Strong Match, Good Match, and Needs Review candidates.
- **Skill Frequency Chart**: Frequency analysis of the most commonly matched skills.
- **Skill Match vs. TF-IDF Scatter Plot**: Visualizes the balance between keyword qualifications and overall narrative relevance.

### 7. Filterable Candidate Table & 1-Click CSV Export
- Interactive minimum score threshold slider and recommendation tier multi-filter.
- Full CSV export containing Candidate names, Filenames, Overall Score, Skill Match %, TF-IDF %, Matched Skills list, and Missing Skills list.

---

## 🏛️ Architecture & Frontend-Backend Integration

TalentLens follows a **modular service architecture**:

```
[Presentation Layer (Streamlit Frontend)]
   ├── Hero Banner & Global Clean White CSS Styling
   ├── Role Input & Real-Time Skill Syncer
   ├── Multi-File In-Memory Uploader / Demo Button
   ├── Interactive Plotly Visualizations
   └── Multi-Tab Inspection & Comparison UI
             │
             │ Direct Python Module Ingestion (In-Memory)
             ▼
[Modular Screening Engine (Backend Services - engine/)]
   ├── extractor.py    --> PyMuPDF text parser & contact/name extractor
   ├── matcher.py      --> Word-boundary regex matching & alias expansion
   ├── nlp.py          --> Scikit-Learn TF-IDF vectorizer & cosine similarity
   ├── experience.py   --> Explicit seniority & experience level extractor
   ├── interview.py    --> Rule-based technical interview question generator
   ├── scoring.py      --> Configurable weighted composite scoring engine
   └── visualizer.py   --> High-contrast Plotly chart factory
```

### Why a Unified Modular Architecture?
Rather than splitting into separate Streamlit and FastAPI containers requiring multi-port networking, complex CORS proxies, and fragile inter-service network calls on free cloud hosting, TalentLens structures backend logic into **clean, decoupled Python services in `engine/`**. 

This provides:
1. **Zero Network Latency**: In-memory byte processing without HTTP overhead.
2. **Effortless Deployment**: Runs as a single self-contained application on Streamlit Cloud or Render.
3. **Complete Unit Testability**: Every backend service in `engine/` is independently imported and verified by automated unit tests.

---

## 🔄 Resume Screening Workflow

```
1. Paste Job Description  -->  2. Auto-Detect Skills  -->  3. Upload Resumes (or Click Demo)
             │                          │                                │
             └──────────────────────────┼────────────────────────────────┘
                                        ▼
                             4. Run Screening & Analysis
                                        │
           ┌────────────────────────────┼────────────────────────────┐
           ▼                            ▼                            ▼
  Overview Analytics           Multi-Candidate Radar        Deep-Dive Inspection
  (Rankings & Donut)           Comparison (Side-by-Side)    (Highlighting & Q&A)
                                        │
                                        ▼
                             5. Filter & Export CSV
```

---

## 📐 Mathematical Formulation & Scoring Mechanics

### 1. Weighted Composite Score
The **Overall Score** balances exact keyword qualification with contextual semantic relevance:

$$\text{Overall Score} = (w_{\text{skill}} \times \text{Skill Match}) + (w_{\text{tfidf}} \times \text{TF-IDF Similarity})$$

- Default weights: $w_{\text{skill}} = 0.60$ (60%), $w_{\text{tfidf}} = 0.40$ (40%).
- Fully adjustable via sidebar sliders. If TF-IDF is disabled, $w_{\text{skill}} = 1.0$.

### 2. Exact Skill Match Percentage
$$\text{Skill Match} = \left(\frac{|\text{Matched Skills}|}{|\text{Required Skills}|}\right) \times 100$$
- Matched using strict regex boundaries `(?<![a-zA-Z0-9_])skill(?![a-zA-Z0-9_])`.
- Special handling for single-letter and symbol languages (e.g. `C` does not falsely match `C++` or `C#`).
- Automatic alias expansion (e.g., `k8s` $\rightarrow$ `kubernetes`, `ml` $\rightarrow$ `machine learning`).

### 3. TF-IDF Contextual Cosine Similarity
Job descriptions and candidate resumes are converted to n-gram term frequency-inverse document frequency vectors:

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \left[\ln\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1\right]$$

Cosine similarity compares the angle between the job vector $\mathbf{v}_{\text{job}}$ and candidate vector $\mathbf{v}_{\text{resume}}$:

$$\text{Cosine Similarity} = \left(\frac{\mathbf{v}_{\text{job}} \cdot \mathbf{v}_{\text{resume}}}{\|\mathbf{v}_{\text{job}}\| \|\mathbf{v}_{\text{resume}}\|}\right) \times 100$$

### 4. Recommendation Thresholds
- **Strong Match ($\ge 80\%$)**: Exceptional skill alignment and narrative relevance.
- **Good Match ($50\% - 79.9\%$)**: Strong core alignment with minor tooling gaps.
- **Needs Review ($< 50\%$)**: Substantial skill deficits or mismatched domain focus.

---

## 📂 Project Structure

```
AI-Resume-Screening/
├── app.py                      # Main Streamlit Application (Clean White SaaS UI)
├── requirements.txt            # Python dependencies (Streamlit, PyMuPDF, Pandas, Scikit-Learn, Plotly)
├── README.md                   # Complete Documentation, Viva Q&A, Deployment Guide
├── generate_samples.py         # Utility to generate benchmark PDF resumes
├── .streamlit/
│   └── config.toml             # Production light theme & headless server config
├── sample_resumes/             # 6 Pre-built PDF benchmark resumes
│   ├── candidate_a_strong.pdf
│   ├── candidate_b_moderate.pdf
│   ├── candidate_c_weak.pdf
│   ├── Alice_Smith.pdf
│   ├── Bob_Johnson.pdf
│   └── Carol_Davis.pdf
├── engine/                     # Modular Backend Engine
│   ├── __init__.py
│   ├── extractor.py            # PDF parsing & candidate name heuristic
│   ├── matcher.py              # Word-boundary regex matching & alias expansion
│   ├── nlp.py                  # TF-IDF vectorization & cosine similarity
│   ├── experience.py           # Seniority & experience level analysis
│   ├── interview.py            # AI-assisted interview question generator
│   ├── visualizer.py           # Plotly interactive chart factory
│   └── scoring.py              # Composite scoring & candidate processing
└── tests/
    └── test_engine.py          # 10 automated test suites verifying all components
```

---

## 💻 Local Installation & Running

### Prerequisites
- Python 3.9+ (tested up to Python 3.14 on macOS, Linux, and Windows)

### Steps
1. Open terminal and navigate to the project folder:
   ```bash
   cd /Users/gunitbatra/Downloads/AI-Resume-Screening
   ```

2. (Optional) Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   ```

3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Launch the application:
   ```bash
   streamlit run app.py
   ```

5. Open your browser at `http://localhost:8501`.

---

## ☁️ Cloud Deployment Guide

### Option 1: Streamlit Community Cloud (Recommended — Free & 1-Click)
1. Push this folder to a GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Deploy TalentLens v2.5"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **"New app"**.
4. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
5. Click **"Deploy"**. Streamlit Cloud will install `requirements.txt` and launch your app with a public URL in ~2 minutes.

### Option 2: Render (Web Service)
1. Connect your GitHub repository to [Render.com](https://render.com/).
2. Create a new **Web Service**.
3. Choose **Python 3** environment.
4. Set Build Command: `pip install -r requirements.txt`
5. Set Start Command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
6. Click **Create Web Service**.

---

## 🧪 Automated Test Suite

TalentLens includes 10 comprehensive unit and integration test suites in `tests/test_engine.py`:

```bash
python3 tests/test_engine.py
```

### Verified Scenarios:
1. `test_empty_and_invalid_inputs`: Empty text, corrupt byte streams, missing files handled without crash.
2. `test_alias_expansion`: Verification of shorthand mapping (`ml` $\rightarrow$ `machine learning`, `k8s` $\rightarrow$ `kubernetes`).
3. `test_skill_suggestion`: Automatic extraction from job descriptions.
4. `test_regex_word_boundary_matching`: Zero substring false positives (`c` vs `cats`, `c` vs `c++`).
5. `test_tfidf_text_similarity`: Cosine similarity calculation consistency.
6. `test_experience_and_seniority_analysis`: Explicit years of experience and seniority detection.
7. `test_interview_question_generator`: Multi-category question generation.
8. `test_resume_skill_highlighting`: Valid HTML mark badge generation.
9. `test_scoring_weights_and_recommendations`: Weight normalizer and recommendation threshold testing.
10. `test_end_to_end_sample_resumes`: Full batch ingestion, ranking, radar chart, and CSV serialization.

---

## 🎓 Comprehensive Viva Voce Q&A

### Q1: What problem does TalentLens solve?
> **Answer**: In high-volume recruitment, manual resume review is labor-intensive, slow, and prone to human cognitive fatigue and subjective bias. TalentLens provides an automated, verifiable decision-support tool that quickly standardizes candidate evaluation, matches explicit competencies, measures contextual relevance, and generates structured interview questions.

### Q2: Why did you combine Rule-Based Skill Matching with TF-IDF instead of using an opaque LLM?
> **Answer**: 
> 1. **Verifiability & Explainability**: In hiring, decisions must be auditable. A recruiter or auditor can trace every percentage point in TalentLens back to exact words in the resume.
> 2. **Zero Hallucination**: LLMs frequently hallucinate skills or project depth. Our regex word-boundary approach guarantees that a skill is only awarded if it literally exists in the resume.
> 3. **Privacy & Cost**: No candidate resumes are transmitted to third-party APIs, ensuring GDPR/privacy compliance and zero inference cost.

### Q3: How do you prevent false positive matches like 'c' matching inside 'cats' or 'java' in 'javascript'?
> **Answer**: We use negative word boundaries `(?<![a-zA-Z0-9_])skill(?![a-zA-Z0-9_])`. Additionally, for single-letter programming languages like `C`, our custom regex engine disallows subsequent symbol characters (`+` or `#`), ensuring `C` only matches standalone C programming and never falsely awards points for `C++` or `C#`.

### Q4: What is TF-IDF and what does Cosine Similarity represent here?
> **Answer**: 
> - **TF (Term Frequency)** measures how frequently a term appears in a document.
> - **IDF (Inverse Document Frequency)** downweights common stop words and upweights distinctive technical terms.
> - **Cosine Similarity** measures the cosine of the angle between two multi-dimensional TF-IDF vectors. It ranges from 0° (identical word distribution) to 90° (completely orthogonal, no overlap), producing a score between 0% and 100% that reflects contextual semantic similarity.

### Q5: How does the Candidate Comparison Radar Chart work?
> **Answer**: It normalizes candidate metrics across 4 independent dimensions:
> 1. Overall Composite Score
> 2. Exact Skill Match Percentage
> 3. Contextual TF-IDF Relevance
> 4. Technical Breadth (percentage of required skills satisfied)
> Plotting these on a radial polar axis allows hiring managers to immediately spot whether a candidate is a focused specialist or a well-rounded generalist.

---

## 🛡️ Limitations & Ethical AI Statement

- **Scanned Resumes & OCR Fallback**: Text extraction utilizes a hybrid dual-pipeline: native PyMuPDF for digital text, with an automatic Tesseract OCR fallback (200 DPI rasterization via Pillow + pytesseract) when scanned or raster-only PDFs are detected.
- **Stylistic Variations**: Candidates who describe skills through alternative idioms without keywords may receive lower keyword scores; this is why TF-IDF contextual scoring is included to capture broader vocabulary.
- **Human-in-the-Loop Requirement**: TalentLens is explicitly designed as a **screening assistant**, not an autonomous hiring agent. All hiring decisions must include human validation.
