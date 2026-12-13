# Multi-Modal Semantic Skill Gap Analysis (MoSSGA)

**MoSSGA Pro — AI Career Readiness Platform**  
*(Research Title: Hybrid Semantic and Multi-Model Approach for AI-Driven Skill Gap Analysis in Workforce Informatics)*

A B.Tech research project and interactive career-readiness web application that analyzes resumes, GitHub repositories, and job descriptions to measure skill alignment, highlight missing foundations, and generate structured learning recommendations.

![Architecture](https://img.shields.io/badge/Architecture-Hybrid%20Semantic%20%2B%20Graph%20%2B%20ML-735384) ![License](https://img.shields.io/badge/License-MIT-green) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue)

---

## Live App & Interfaces

- **Streamlit Web App (`app.py`)**: Primary user interface featuring **Skill Analyzer**, **Skill Map**, **How It Works**, and **System Status** views, sample demo profiles, collapsed **Advanced Settings**, and downloadable PDF/JSON reports.
- **FastAPI Backend (`api/main.py`)**: REST API endpoint (`POST /api/analyze`, `GET /api/health`) wrapping the shared `src/` pipeline.
- **React Frontend (`frontend/`)**: Optional SPA client configured to talk to the FastAPI backend.

---

## Abstract & Methodology

The objective of **Multi-Modal Semantic Skill Gap Analysis (MoSSGA)** is to evaluate skill alignment across heterogeneous workforce inputs (PDF/DOCX resumes, public GitHub profiles, and unstructured job descriptions) without relying solely on brittle keyword overlap.

The scoring engine combines three layers (`src/hybrid_scorer.py`):
1. **Semantic Layer (SBERT)**: Uses `Sentence-Transformers` (`all-MiniLM-L6-v2`, 384-d embeddings) and canonical alias resolution (`SKILL_ALIASES`) to match equivalent skills (e.g., `ML` ↔ `Machine Learning`, `k8s` ↔ `Kubernetes`).
2. **Skill Connections / Knowledge Graph Layer (`NetworkX`)**: A directed ontology (`SKILL_TAXONOMY`) tracks prerequisite relationships and related technologies, giving full credit (`1.0`) for exact skills and partial credit (`0.5`) for adjacent graph neighbors.
3. **Machine Learning Severity Layer (`XGBoost`)**: Predicts gap severity in `[0, 1]` from `[semantic_score, graph_score, norm_missing, norm_total]`, converted via `(1.0 - severity_prediction) × 100`.

### Final Hybrid Score Formula

$$ \text{Final Score} = (0.4 \times \text{Semantic Score}) + (0.3 \times \text{Graph Score}) + (0.3 \times \text{ML Prediction Component}) $$

### Cross-Modal Fusion (`src/multimodal_fusion.py`)

Skills extracted from resumes (default weight `0.60`) and public GitHub repositories (default weight `0.40`) are fused into a unified confidence profile:
- **Both sources**: `min(resume_weight + github_weight, 1.0)`
- **Resume only**: `resume_weight × 0.80`
- **GitHub only**: `github_weight × 0.75`

---

## System Architecture

```text
       UNSTRUCTURED DATA INGESTION
   (PDF/DOCX Resumes, GitHub REST API, Job Descriptions)
                 │
                 ▼
       MULTI-MODAL FEATURE EXTRACTION
   (pdfminer.six / python-docx, spaCy NLP, GitHub Profiler)
                 │
                 ▼
   ┌─────────────────────────────────────┐
   │        HYBRID AI ARCHITECTURE       │
   │                                     │
   │  1. Semantic Layer (SBERT + Aliases)│
   │  2. Knowledge Graph (NetworkX)      │
   │  3. Gap Severity Model (XGBoost)    │
   └─────────────────┬───────────────────┘
                     ▼
      INTERPRETABLE RESULTS & LEARNING PLAN
   (Skill Explanations, Learning Roadmap, PDF/JSON Export)
```

---

## Core Modules (`src/`)

- `src/parser.py`: Extracts text from `.pdf` (`pdfminer.six`) and `.docx` (`python-docx`) files.
- `src/preprocessing.py`: Cleans text, lemmatizes tokens via `spaCy` (`en_core_web_sm`), and extracts curated skills.
- `src/matcher.py`: Computes TF-IDF cosine similarity and cached Sentence-BERT similarity.
- `src/semantic_skill_matcher.py`: Performs alias resolution, SBERT skill matching, and gap severity scoring.
- `src/github_analyzer.py`: Queries the GitHub REST API for languages, topics, descriptions, and repository complexity.
- `src/multimodal_fusion.py`: Fuses resume and GitHub skills with confidence weighting.
- `src/knowledge_graph.py`: Builds the `NetworkX DiGraph` ontology (`SKILL_TAXONOMY`), computes graph scores, and identifies missing prerequisites.
- `src/ml_model.py`: Loads `data/ml_model.pkl` or trains an `XGBRegressor` fallback (`seed=42`) for severity prediction.
- `src/hybrid_scorer.py`: Computes the tripartite weighted hybrid score (`0.4 / 0.3 / 0.3`).
- `src/explainability.py`: Generates plain-English explanations and prerequisite warnings for missing skills.
- `src/workforce_module.py` & `src/career_intelligence.py`: Builds learning roadmaps, role benchmarks (`ROLE_SKILL_DB`), and suggested next skills.
- `src/mossga_engine.py`: End-to-end pipeline orchestrator (`run_mossga_pipeline`).

---

## Quick Start

### 1. Run the Streamlit App (Primary UI)

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(Note: `requirements.txt` pins `spacy>=3.8.0,<3.9.0` and includes the prebuilt `en_core_web_sm-3.8.0` wheel URL for cloud deployments such as Streamlit Community Cloud.)*

### 2. Run the FastAPI Backend & React Frontend (Optional)

```bash
# Terminal 1: FastAPI backend
uvicorn api.main:app --reload --port 8000

# Terminal 2: React SPA
cd frontend
npm install
npm run dev
```

### 3. Run Pipeline Verification & Evaluation

```bash
python verify_mossga.py
python evaluate_hybrid.py
```

---

## Evaluation & Visual Charts

- `evaluate_hybrid.py` compares the baseline SBERT-only skill match against the tripartite Hybrid model across 20 simulated candidate profiles (5 base skill combinations), showing how graph prerequisite awareness and ML severity calibration balance scores when candidates miss foundational skills or hold adjacent skills.
- Illustrative visualization assets included in the repository:
  - ![Semantic Comparison Chart](mossga_semantic_comparison_chart.png)
  - ![Multi-Modal Fusion Chart](mossga_fusion_chart.png)

> **Limitations & Responsible Interpretation:** Match scores reflect text and public repository alignment with the pasted job description; they are **not** a hiring probability. Skill extraction operates on the curated `COMMON_SKILLS` dictionary and `SKILL_TAXONOMY` graph, so skills phrased outside those sets may go undetected and do not prove a candidate lacks them.

---

## License

This original research project is provided under the MIT License.
