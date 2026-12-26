from __future__ import annotations
import html
import json
import os
import tempfile
import textwrap
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.matcher import calculate_similarity, calculate_sbert_similarity
from src.parser import extract_text
from src.preprocessing import clean_text, extract_skills, preprocess_text, nlp as spacy_nlp
from src.mossga_engine import run_mossga_pipeline, generate_mossga_recommendations
from src.semantic_skill_matcher import semantic_skill_match, calculate_semantic_gap_score
from src.multimodal_fusion import fuse_skill_profiles, generate_fusion_summary
from src.explainability import explainability_engine
from src.workforce_module import workforce_engine
from src.career_intelligence import (
  ROLE_SKILL_DB,
  estimate_level,
  generate_skill_gap_and_roadmap,
  generate_job_recommendations,
  generate_career_guidance,
)
from src.knowledge_graph import SKILL_TAXONOMY, SkillKnowledgeGraph, skill_kg
from src.ml_model import ml_model
from src.hybrid_scorer import hybrid_scorer

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------

st.set_page_config(
  page_title="MoSSGA Pro — AI Career Readiness Platform",
  page_icon="🎯",
  layout="wide",
  initial_sidebar_state="expanded",
)

RESEARCH_PROJECT_TITLE = "Multi-Modal Semantic Skill Gap Analysis (MoSSGA)"
TAGLINE = "AI Career Readiness Platform"

# ---------------------------------------------------------------------------
# Unified Purple & White Theme CSS (Accessible, Responsive, Low Clutter)
# ---------------------------------------------------------------------------

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

  /* ── Global Canvas & Viewport Fix ───────────────────────── */
  html, body {
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    overflow-x: hidden !important;
  }
  .stApp {
    background: #f6f4fb !important;
    color: #1a1523 !important;
    font-family: 'Inter', 'Plus Jakarta Sans', sans-serif !important;
  }

  /* Keep Streamlit header visible & transparent so sidebar toggle & cloud bar never overlap content */
  header[data-testid="stHeader"] {
    background: rgba(246, 244, 251, 0.85) !important;
    backdrop-filter: blur(8px) !important;
    height: 2.75rem !important;
  }
  div[data-testid="stDecoration"] { display: none !important; }
  footer { display: none !important; }

  .stMainBlockContainer,
  .block-container {
    padding-top: 3.1rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1400px !important;
  }
  @media (max-width: 768px) {
    .stMainBlockContainer,
    .block-container {
      padding-left: 0.9rem !important;
      padding-right: 0.9rem !important;
      padding-top: 3rem !important;
      padding-bottom: 2rem !important;
    }
    .kpi-val { font-size: 1.55rem !important; }
    .hero-h1 { font-size: 1.35rem !important; }
  }

  /* ── Sidebar Styling ────────────────────────────────────── */
  section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e8e0f0 !important;
  }
  section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1rem !important;
  }
  section[data-testid="stSidebar"] h1,
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3,
  section[data-testid="stSidebar"] h4 {
    color: #1a1523 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
  }
  section[data-testid="stSidebar"] p,
  section[data-testid="stSidebar"] label,
  section[data-testid="stSidebar"] .stCaption {
    color: #5b5568 !important;
  }
  section[data-testid="stSidebar"] hr {
    border-color: #ebe6f3 !important;
    margin: 0.75rem 0 !important;
  }

  /* Sidebar Buttons: Active Nav (primary) vs Inactive Nav / Demo (secondary) */
  section[data-testid="stSidebar"] button[kind="primary"],
  section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: #f1ecf7 !important;
    color: #5e3d70 !important;
    border: 1px solid #d7c7ea !important;
    border-left: 4px solid #735384 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.87rem !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.55rem 0.85rem !important;
    box-shadow: 0 1px 4px rgba(115, 83, 132, 0.08) !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 2.4rem !important;
  }
  section[data-testid="stSidebar"] button[kind="primary"] p,
  section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {
    color: #5e3d70 !important;
    font-weight: 700 !important;
    white-space: normal !important;
    line-height: 1.3 !important;
  }

  section[data-testid="stSidebar"] button[kind="secondary"],
  section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: #ffffff !important;
    color: #363042 !important;
    border: 1px solid #e6dff0 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.5rem 0.85rem !important;
    box-shadow: none !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 2.35rem !important;
    transition: background 0.15s ease, border-color 0.15s ease !important;
  }
  section[data-testid="stSidebar"] button[kind="secondary"]:hover,
  section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
    background: #f7f3fc !important;
    border-color: #735384 !important;
    color: #5e3d70 !important;
  }
  section[data-testid="stSidebar"] button[kind="secondary"] p,
  section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p {
    color: #363042 !important;
    white-space: normal !important;
    line-height: 1.3 !important;
  }

  /* Sidebar Expander (Advanced Settings) */
  section[data-testid="stSidebar"] details[data-testid="stExpander"] {
    background: #faf8fd !important;
    border: 1px solid #e6dff0 !important;
    border-radius: 12px !important;
  }
  section[data-testid="stSidebar"] details[data-testid="stExpander"] summary {
    color: #1a1523 !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
  }

  /* ── Typography ─────────────────────────────────────────── */
  h1, h2, h3, h4, h5 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: -0.02em !important;
    color: #1a1523 !important;
  }
  .stMarkdown p, .stMarkdown li {
    color: #4a4458;
  }
  .stMarkdown strong, .stMarkdown b {
    color: #1a1523;
  }

  /* ── Compact Workspace Header & Hero ────────────────────── */
  .mossga-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 14px;
    padding: 10px 18px;
    margin-bottom: 0.9rem;
    box-shadow: 0 2px 8px rgba(115, 83, 132, 0.04);
  }
  .topbar-left {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand-logo-mark {
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg, #735384, #8d6ca0);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem;
    color: #ffffff;
    font-weight: 800;
    flex-shrink: 0;
  }
  .topbar-crumb {
    font-size: 0.72rem;
    font-weight: 700;
    color: #6b6578;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .topbar-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.02rem;
    font-weight: 800;
    color: #1a1523;
  }
  .brand-badge {
    display: inline-block;
    background: #f1ecf7;
    color: #5e3d70;
    border: 1px solid #d7c7ea;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    vertical-align: middle;
    margin-left: 6px;
  }
  .nav-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .status-ready {
    display: inline-flex; align-items: center; gap: 7px;
    background: #ecfdf5; border: 1px solid #a7f3d0;
    border-radius: 999px; padding: 5px 12px;
    font-size: 0.76rem; font-weight: 600;
    color: #065f46;
  }
  .status-degraded {
    display: inline-flex; align-items: center; gap: 7px;
    background: #fffbeb; border: 1px solid #fde68a;
    border-radius: 999px; padding: 5px 12px;
    font-size: 0.76rem; font-weight: 600;
    color: #92400e;
  }
  .status-dot-green {
    width: 7px; height: 7px; border-radius: 50%;
    background: #10b981; display: inline-block;
  }
  .status-dot-amber {
    width: 7px; height: 7px; border-radius: 50%;
    background: #f59e0b; display: inline-block;
  }
  .nav-gh-btn {
    display: inline-flex; align-items: center; gap: 6px;
    background: #1a1523; color: #ffffff !important;
    border-radius: 999px; padding: 6px 14px;
    font-size: 0.76rem; font-weight: 600;
    text-decoration: none;
  }
  .nav-gh-btn:hover { background: #332945; color: #ffffff !important; }

  /* Compact Hero Banner */
  .hero-compact {
    background: linear-gradient(135deg, #ffffff 0%, #f3edf9 100%);
    border: 1px solid #e4dbf0;
    border-radius: 16px;
    padding: 18px 22px;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(115, 83, 132, 0.04);
  }
  .hero-h1 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    color: #1a1523;
    letter-spacing: -0.03em;
    margin: 4px 0 6px 0;
    line-height: 1.2;
  }
  .hero-desc {
    font-size: 0.94rem;
    color: #4a4458;
    margin: 0;
    line-height: 1.5;
    max-width: 820px;
  }
  .research-note {
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid #e8e0f0;
    font-size: 0.78rem;
    color: #5b5568;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }

  /* ── Cards, Containers & Panels ─────────────────────────── */
  .glass-card {
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 0.9rem;
    box-shadow: 0 2px 8px rgba(115, 83, 132, 0.04);
    color: #1a1523;
  }
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #e8e0f0 !important;
    border-radius: 14px !important;
    padding: 16px 18px !important;
    box-shadow: 0 2px 8px rgba(115, 83, 132, 0.04) !important;
  }
  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 10px;
    gap: 8px;
    flex-wrap: wrap;
  }
  .panel-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.98rem;
    font-weight: 700;
    color: #1a1523;
  }
  .panel-sub {
    font-size: 0.8rem;
    color: #5b5568;
  }

  /* ── KPI Cards ──────────────────────────────────────────── */
  .kpi-card {
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 2px 8px rgba(115, 83, 132, 0.04);
    height: 100%;
    margin-bottom: 0.5rem;
  }
  .kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }
  .kpi-label {
    font-size: 0.82rem;
    font-weight: 700;
    color: #4a4458;
  }
  .kpi-main {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .kpi-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    color: #1a1523;
    letter-spacing: -0.03em;
    line-height: 1.1;
  }
  .kpi-unit {
    font-size: 0.88rem;
    font-weight: 600;
    color: #6b6578;
    margin-left: 2px;
  }
  .kpi-foot {
    margin-top: 7px;
    font-size: 0.77rem;
    color: #5b5568;
    font-weight: 500;
  }

  .kpi-pill {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
  }
  .pill-green  { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
  .pill-amber  { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
  .pill-red    { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
  .pill-plum   { background: #f3edf9; color: #5e3d70; border: 1px solid #d7c7ea; }
  .pill-blue   { background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; }

  .score-card {
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 14px;
    padding: 16px 14px;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(115, 83, 132, 0.04);
  }
  .score-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #735384, #9b7fa8);
  }
  .score-val {
    display: block;
    font-size: 1.95rem;
    font-weight: 800;
    color: #1a1523;
    line-height: 1.15;
    font-family: 'Plus Jakarta Sans', sans-serif;
  }
  .score-lbl {
    display: block;
    font-size: 0.74rem;
    color: #5b5568;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 4px;
  }
  .col-green  { color: #047857 !important; }
  .col-yellow { color: #b45309 !important; }
  .col-red    { color: #b91c1c !important; }
  .col-blue   { color: #1d4ed8 !important; }
  .col-purple { color: #6a4878 !important; }

  /* ── Progress Bars & Rows ───────────────────────────────── */
  .health-bar-wrap { margin-bottom: 12px; }
  .health-bar-head {
    display: flex; justify-content: space-between;
    font-size: 0.83rem; font-weight: 600; color: #1a1523;
    margin-bottom: 4px;
  }
  .health-bar-track {
    width: 100%; height: 9px;
    background: #efeaf6;
    border-radius: 999px;
    overflow: hidden;
  }
  .health-bar-fill {
    height: 100%;
    border-radius: 999px;
  }
  .check-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 12px;
    border: 1px solid #ede7f5;
    background: #fbfafd;
    border-radius: 10px;
    margin-bottom: 6px;
    font-size: 0.84rem;
    color: #1a1523;
    gap: 8px;
  }
  .match-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 14px;
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 10px;
    margin-bottom: 6px;
    gap: 8px;
    flex-wrap: wrap;
  }
  .source-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 12px;
    border-radius: 9px;
    margin: 5px 0;
    font-size: 0.84rem;
    font-weight: 600;
  }
  .source-both   { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
  .source-resume { background: #f3edf9; color: #5e3d70; border: 1px solid #d7c7ea; }
  .source-github { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }

  /* ── Section Titles & Skill Badges ──────────────────────── */
  .sidebar-section-title {
    font-size: 0.72rem;
    font-weight: 700;
    color: #5b5568;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 0.9rem 0 0.4rem 0;
    padding-bottom: 4px;
    border-bottom: 1px solid #ede8f4;
  }
  .input-section-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: #5e3d70;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin: 0 0 0.45rem 0;
  }
  .req-tag {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 1px 7px;
    border-radius: 999px;
    background: #f3edf9;
    color: #5e3d70;
    border: 1px solid #d7c7ea;
    margin-left: 6px;
    vertical-align: middle;
  }
  .hero-badge {
    display: inline-block;
    background: #f1ecf7;
    border: 1px solid #d7c7ea;
    color: #5e3d70;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 0.72rem;
    font-weight: 700;
  }

  .skill-badge {
    display: inline-block;
    background: #f3edf9;
    color: #5e3d70;
    border: 1px solid #d7c7ea;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px;
  }
  .skill-badge-red {
    display: inline-block;
    background: #fef2f2;
    color: #991b1b;
    border: 1px solid #fecaca;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px;
  }
  .skill-badge-green {
    display: inline-block;
    background: #ecfdf5;
    color: #065f46;
    border: 1px solid #a7f3d0;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px;
  }
  .skill-badge-amber {
    display: inline-block;
    background: #fffbeb;
    color: #92400e;
    border: 1px solid #fde68a;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px;
  }
  .skill-badge-blue {
    display: inline-block;
    background: #eff6ff;
    color: #1e40af;
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px;
  }

  .mode-badge {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
  }
  .mode-full     { background: #f3edf9; color: #5e3d70; border: 1px solid #d7c7ea; }
  .mode-partial  { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
  .mode-guidance { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }

  .roadmap-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 15px 18px;
    margin-bottom: 10px;
    border-left: 4px solid #735384;
    border-top: 1px solid #e8e0f0;
    border-right: 1px solid #e8e0f0;
    border-bottom: 1px solid #e8e0f0;
    color: #1a1523;
  }
  .roadmap-beginner     { border-left-color: #059669; }
  .roadmap-intermediate { border-left-color: #735384; }
  .roadmap-advanced     { border-left-color: #2563eb; }

  .privacy-box {
    background: #f9f7fc;
    border: 1px solid #e6dff0;
    border-radius: 12px;
    padding: 10px 14px;
    font-size: 0.8rem;
    color: #4a4458;
    margin-top: 0.65rem;
    line-height: 1.5;
  }

  .disclaimer-box {
    background: #fcfbfe;
    border: 1px solid #e6dff0;
    border-left: 3.5px solid #735384;
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.82rem;
    color: #4a4458;
    margin: 0.5rem 0 0.9rem 0;
  }

  /* ── Input Widgets & Buttons ────────────────────────────── */
  .stTextInput > div > div > input,
  .stTextArea > div > div > textarea,
  .stSelectbox > div > div {
    background: #faf9fd !important;
    border: 1px solid #d8cde8 !important;
    border-radius: 10px !important;
    color: #1a1523 !important;
    font-size: 0.9rem !important;
  }
  .stTextInput > div > div > input:focus,
  .stTextArea > div > div > textarea:focus {
    border-color: #735384 !important;
    box-shadow: 0 0 0 2px rgba(115, 83, 132, 0.14) !important;
    background: #ffffff !important;
  }
  .stTextInput > div > div > input::placeholder,
  .stTextArea > div > div > textarea::placeholder { color: #7a7488 !important; }
  .stTextInput label, .stTextArea label, .stSelectbox label,
  .stSlider label, .stFileUploader label, .stCheckbox label,
  .stCheckbox label p {
    color: #1a1523 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
  }

  section[data-testid="stFileUploaderDropzone"] {
    background: #faf9fd !important;
    border: 1.5px dashed #c7b6de !important;
    border-radius: 12px !important;
    padding: 0.85rem !important;
  }
  section[data-testid="stFileUploaderDropzone"] * {
    color: #363042 !important;
  }

  /* Main Area Buttons */
  .stMain button[kind="primary"],
  .stMain [data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #735384, #87639a) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    padding: 0.62rem 1.2rem !important;
    box-shadow: 0 3px 10px rgba(115, 83, 132, 0.22) !important;
  }
  .stMain button[kind="primary"]:hover,
  .stMain [data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #5f426e, #735384) !important;
  }
  .stMain button[kind="primary"] p,
  .stMain [data-testid="stBaseButton-primary"] p {
    color: #ffffff !important;
    font-weight: 600 !important;
  }

  .stMain button[kind="secondary"],
  .stMain [data-testid="stBaseButton-secondary"],
  .stDownloadButton > button {
    background: #ffffff !important;
    color: #363042 !important;
    border: 1px solid #d7c7ea !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
  }
  .stMain button[kind="secondary"]:hover,
  .stMain [data-testid="stBaseButton-secondary"]:hover,
  .stDownloadButton > button:hover {
    background: #f5f1fa !important;
    color: #5e3d70 !important;
    border-color: #735384 !important;
  }
  .stDownloadButton > button p {
    color: #363042 !important;
  }

  /* ── Tabs ───────────────────────────────────────────────── */
  .stTabs [data-baseweb="tab-list"] {
    background: #ffffff !important;
    border: 1px solid #e8e0f0 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    overflow-x: auto !important;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px !important;
    color: #5b5568 !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 7px 14px !important;
    white-space: nowrap !important;
  }
  .stTabs [aria-selected="true"] {
    background: #f1ecf7 !important;
    color: #5e3d70 !important;
    font-weight: 700 !important;
  }

  /* ── Metric Cards ───────────────────────────────────────── */
  div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #e8e0f0 !important;
    border-radius: 14px !important;
    padding: 14px 16px !important;
    box-shadow: 0 2px 6px rgba(115, 83, 132, 0.04) !important;
  }
  div[data-testid="stMetricValue"] {
    color: #1a1523 !important;
    font-weight: 800 !important;
    font-size: 1.55rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
  }
  div[data-testid="stMetricLabel"] {
    color: #5b5568 !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
  }

  .stProgress > div > div > div { background: linear-gradient(90deg, #735384, #9b7fa8) !important; }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: #f6f4fb; }
  ::-webkit-scrollbar-thumb { background: #d8cce8; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# System Readiness Check (Real Runtime Status, No Fake Values)
# ---------------------------------------------------------------------------

def check_system_readiness() -> dict:
  """Inspects real status of required local components without forcing network downloads."""
  from src import matcher as matcher_mod
  spacy_ready = spacy_nlp is not None
  graph_ready = skill_kg.graph.number_of_nodes() > 0
  ml_ready = ml_model.model is not None
  scorer_ready = hybrid_scorer is not None
  sbert_cached = matcher_mod._sbert_model is not None

  all_required_ready = spacy_ready and graph_ready and ml_ready and scorer_ready
  return {
    "overall_ready": all_required_ready,
    "spacy_ready": spacy_ready,
    "graph_ready": graph_ready,
    "graph_nodes": skill_kg.graph.number_of_nodes(),
    "graph_edges": skill_kg.graph.number_of_edges(),
    "ml_ready": ml_ready,
    "scorer_ready": scorer_ready,
    "sbert_cached": sbert_cached,
  }


# ---------------------------------------------------------------------------
# Plotly Light Theme & Minimal Pure-Python PDF Report Helpers
# ---------------------------------------------------------------------------

def plotly_light_layout(fig, height=340, title=None):
  """Apply consistent accessible purple/white theme to all Plotly charts."""
  updates = dict(
    template="simple_white",
    height=height,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(246,244,251,0.35)",
    font=dict(family="Inter, sans-serif", color="#4a4458", size=12),
    margin=dict(l=20, r=20, t=44 if title else 24, b=24),
  )
  if title:
    updates["title"] = dict(
      text=title,
      font=dict(color="#1a1523", size=14, family="Plus Jakarta Sans"),
      x=0.02,
    )
  fig.update_layout(**updates)
  fig.update_xaxes(
    gridcolor="rgba(115,83,132,0.08)",
    linecolor="rgba(115,83,132,0.16)",
    tickfont=dict(color="#5b5568"),
  )
  fig.update_yaxes(
    gridcolor="rgba(115,83,132,0.08)",
    linecolor="rgba(115,83,132,0.16)",
    tickfont=dict(color="#5b5568"),
  )
  return fig


def build_score_donut(score_value: float) -> go.Figure:
  """Create a clean donut gauge for the Overall Match Score / readiness."""
  val = max(0.0, min(100.0, float(score_value or 0)))
  remainder = max(0.0, 100.0 - val)
  ring_color = "#735384" if val >= 65 else ("#d97706" if val >= 40 else "#dc2626")

  fig = go.Figure(data=[
    go.Pie(
      values=[val, remainder],
      labels=["Score", "Remaining"],
      hole=0.72,
      sort=False,
      direction="clockwise",
      textinfo="none",
      hoverinfo="label+percent",
      marker=dict(colors=[ring_color, "#ece6f5"], line=dict(width=0)),
    )
  ])
  fig.update_layout(
    height=205,
    margin=dict(l=8, r=8, t=8, b=8),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    showlegend=False,
    annotations=[
      dict(
        text=f"<b>{val:.0f}</b><br><span style='font-size:11px;color:#5b5568;'>out of 100</span>",
        x=0.5,
        y=0.5,
        font=dict(size=24, color="#1a1523", family="Plus Jakarta Sans"),
        showarrow=False,
      )
    ],
  )
  return fig


def _pdf_escape(text: str) -> str:
  """Sanitize text to Latin-1 printable characters and escape PDF literal parentheses."""
  clean = text.encode("latin-1", "replace").decode("latin-1")
  return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf_report_bytes(report_lines: list[str]) -> bytes:
  """Generates a valid single/multi-page PDF report with word wrapping and no external PDF deps."""
  wrapped_lines: list[str] = []
  for raw_line in report_lines:
    if not raw_line:
      wrapped_lines.append("")
    else:
      wrapped_lines.extend(textwrap.wrap(str(raw_line), width=88, break_long_words=True) or [""])

  lines_per_page = 46
  pages_lines = [
    wrapped_lines[i:i + lines_per_page]
    for i in range(0, max(1, len(wrapped_lines)), lines_per_page)
  ]

  objects: list[bytes] = []
  # 1: Catalog, 2: Pages placeholder, 3: Font
  objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
  objects.append(b"")  # placeholder for Pages object (id 2)
  objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

  page_ids = []
  next_id = 4
  for page_chunk in pages_lines:
    stream_cmds = ["BT", "/F1 10 Tf", "50 755 Td", "14 TL"]
    for idx, line in enumerate(page_chunk):
      escaped = _pdf_escape(line)
      if idx == 0:
        stream_cmds.append(f"({escaped}) Tj")
      else:
        stream_cmds.append(f"T* ({escaped}) Tj")
    stream_cmds.append("ET")
    stream_bytes = "\n".join(stream_cmds).encode("latin-1")

    content_id = next_id
    page_id = next_id + 1
    next_id += 2

    objects.append(
      f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
      + stream_bytes
      + b"\nendstream\nendobj\n"
    )
    objects.append(
      f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
      f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode("latin-1")
    )
    page_ids.append(page_id)

  kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
  objects[1] = f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>\nendobj\n".encode("latin-1")

  pdf_buf = bytearray(b"%PDF-1.4\n")
  offsets = [0]
  for obj in objects:
    offsets.append(len(pdf_buf))
    pdf_buf.extend(obj)

  xref_pos = len(pdf_buf)
  pdf_buf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
  pdf_buf.extend(b"0000000000 65535 f \n")
  for off in offsets[1:]:
    pdf_buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

  pdf_buf.extend(
    f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
  )
  return bytes(pdf_buf)


RESUME_STYLES = {
  "Classic ATS": {
    "accent_hex": "#111827",
    "accent_rgb": (0.067, 0.094, 0.153),
    "soft_bg": "#ffffff",
    "badge_bg": "#f3f4f6",
    "badge_fg": "#111827",
    "desc": "Crisp single-column engineering resume: ALL-CAPS bold headers, solid black section rules, right-aligned dates & links, categorized skills.",
  },
  "Modern Purple": {
    "accent_hex": "#735384",
    "accent_rgb": (0.451, 0.325, 0.518),
    "soft_bg": "#f7f3fc",
    "badge_bg": "#f1ecf7",
    "badge_fg": "#5e3d70",
    "desc": "Same structured ATS layout with a subtle plum accent header and soft skill pills.",
  },
  "Minimalist Executive": {
    "accent_hex": "#1e3a8a",
    "accent_rgb": (0.118, 0.227, 0.541),
    "soft_bg": "#fbfcfe",
    "badge_bg": "#eff6ff",
    "badge_fg": "#1e3a8a",
    "desc": "Clean executive layout with a refined navy left accent and crisp dividers.",
  },
}


def _split_right_aligned(line: str) -> tuple[str, str]:
  """Splits 'Left Title :: Right Date/Link' into (left, right)."""
  if "::" in line:
    left, right = line.split("::", 1)
    return left.strip(), right.strip()
  return line.strip(), ""


def _estimate_pdf_width(text: str, font_size: float, is_bold: bool = False) -> float:
  """Approximate Helvetica string width in PDF points for right-alignment."""
  factor = 0.54 if is_bold else 0.49
  return len(text) * font_size * factor


def build_resume_text_from_builder(
  name: str,
  contact: str,
  headline: str,
  summary: str,
  education: str,
  experience: str,
  projects: str,
  skills: str,
  links: str = "",
  certifications: str = "",
  languages: str = "",
) -> str:
  """Combines builder fields into structured ATS-readable plain text for MoSSGA extraction."""
  sections = []
  header_parts = [p.strip() for p in (name, headline, contact, links) if p and p.strip()]
  if header_parts:
    sections.append("\n".join(header_parts))
  for sec_name, body in [
    ("Summary", summary),
    ("Education", education),
    ("Experience", experience),
    ("Projects", projects),
    ("Technical Skills", skills),
    ("Certifications", certifications),
    ("Languages", languages),
  ]:
    if body and body.strip():
      clean_body = body.replace("::", "|").strip()
      sections.append(f"{sec_name}\n{clean_body}")
  return "\n\n".join(sections)


def render_styled_resume_preview(
  style_name: str,
  name: str,
  contact: str,
  headline: str,
  summary: str,
  education: str,
  experience: str,
  projects: str,
  skills: str,
  links: str = "",
  certifications: str = "",
  languages: str = "",
) -> str:
  """Renders an HTML resume preview closely matching the crisp single-column ATS engineering style."""
  cfg = RESUME_STYLES.get(style_name, RESUME_STYLES["Classic ATS"])
  accent = cfg["accent_hex"]
  bg = cfg["soft_bg"]
  is_classic = style_name == "Classic ATS"

  if is_classic:
    header_style = "padding:0 0 6px 0;"
    rule_css = "border-bottom:1.5px solid #111827;"
  elif style_name == "Modern Purple":
    header_style = f"background:{bg}; border-top:4px solid {accent}; padding:12px 14px; border-radius:6px; margin-bottom:4px;"
    rule_css = f"border-bottom:1.4px solid {accent};"
  else:
    header_style = f"border-left:4px solid {accent}; padding:4px 0 6px 12px; background:{bg};"
    rule_css = f"border-bottom:1.3px solid {accent};"

  def _sec_head(title: str) -> str:
    return (
      f"<div style='font-size:0.78rem; font-weight:800; color:{accent}; text-transform:uppercase; "
      f"letter-spacing:0.04em; {rule_css} padding-bottom:2px; margin:11px 0 5px 0;'>{html.escape(title)}</div>"
    )

  def _render_entries(body: str) -> str:
    if not body or not body.strip():
      return ""
    out = []
    for raw in body.strip().splitlines():
      ln = raw.strip()
      if not ln:
        continue
      if ln.startswith(("- ", "• ", "* ")):
        txt = ln[2:].strip()
        out.append(
          f"<div style='display:flex; gap:6px; margin:2px 0 2px 10px; font-size:0.79rem; color:#1f2937; line-height:1.38;'>"
          f"<span>•</span><span>{html.escape(txt)}</span></div>"
        )
      elif ln.lower().startswith("tech:"):
        out.append(
          f"<div style='font-size:0.76rem; font-style:italic; color:#374151; margin:1px 0 3px 0;'>"
          f"{html.escape(ln[5:].strip())}</div>"
        )
      else:
        left, right = _split_right_aligned(ln)
        if right:
          right_style = "text-decoration:underline;" if any(k in right.lower() for k in ("github", "demo", "link", "http", "portfolio")) else "font-style:italic;"
          out.append(
            f"<div style='display:flex; justify-content:space-between; align-items:baseline; gap:10px; margin-top:5px;'>"
            f"  <span style='font-size:0.81rem; font-weight:700; color:#111827;'>{html.escape(left)}</span>"
            f"  <span style='font-size:0.77rem; color:#111827; white-space:nowrap; {right_style}'>{html.escape(right)}</span>"
            f"</div>"
          )
        else:
          out.append(
            f"<div style='font-size:0.8rem; color:#1f2937; margin:2px 0; line-height:1.4;'>{html.escape(left)}</div>"
          )
    return "".join(out)

  def _sec_block(title: str, body: str, plain_paragraph: bool = False) -> str:
    if not body or not body.strip():
      return ""
    if plain_paragraph:
      inner = f"<div style='font-size:0.79rem; color:#1f2937; line-height:1.42;'>{html.escape(body.strip())}</div>"
    else:
      inner = _render_entries(body)
    return f"{_sec_head(title)}{inner}"

  skills_html = ""
  if skills and skills.strip():
    skill_lines = [s.strip() for s in skills.strip().splitlines() if s.strip()]
    has_categories = any(":" in sl for sl in skill_lines)
    if has_categories or is_classic:
      parts = []
      for sl in skill_lines:
        if ":" in sl:
          cat, vals = sl.split(":", 1)
          parts.append(
            f"<div style='font-size:0.79rem; color:#1f2937; margin:2px 0; line-height:1.38;'>"
            f"<b style='color:#111827;'>{html.escape(cat.strip())}:</b> {html.escape(vals.strip())}</div>"
          )
        else:
          parts.append(
            f"<div style='font-size:0.79rem; color:#1f2937; margin:2px 0; line-height:1.38;'>{html.escape(sl)}</div>"
          )
      skills_html = f"{_sec_head('Technical Skills')}{''.join(parts)}"
    else:
      pills = "".join(
        f"<span style='display:inline-block; background:{cfg['badge_bg']}; color:{cfg['badge_fg']}; "
        f"padding:2px 8px; border-radius:999px; font-size:0.74rem; font-weight:600; margin:2px;'>{html.escape(s.strip())}</span>"
        for s in skills.split(",") if s.strip()
      )
      skills_html = f"{_sec_head('Technical Skills')}{pills}"

  disp_name = html.escape((name.strip() or "YOUR NAME").upper())
  disp_head = f"<div style='font-size:0.84rem; font-weight:600; color:#1f2937; margin-top:2px;'>{html.escape(headline.strip())}</div>" if headline.strip() else ""
  disp_contact = f"<div style='font-size:0.78rem; color:#374151; margin-top:1px;'>{html.escape(contact.strip())}</div>" if contact.strip() else ""
  disp_links = ""
  if links and links.strip():
    link_parts = [p.strip() for p in links.split("|") if p.strip()]
    joined_links = " &nbsp;|&nbsp; ".join(
      f"<span style='text-decoration:underline; color:{accent}; font-weight:600;'>{html.escape(p)}</span>"
      for p in link_parts
    )
    disp_links = f"<div style='font-size:0.77rem; margin-top:2px;'>{joined_links}</div>"

  return (
    f"<div style='background:#ffffff; border:1px solid #d1d5db; border-radius:6px; padding:22px 26px; "
    f"font-family:Georgia, \"Times New Roman\", Inter, sans-serif; color:#111827; box-shadow:0 2px 10px rgba(0,0,0,0.05);'>"
    f"  <div style='{header_style}'>"
    f"    <div style='font-size:1.45rem; font-weight:800; letter-spacing:0.03em; color:{accent}; line-height:1.15;'>{disp_name}</div>"
    f"    {disp_head}{disp_contact}{disp_links}"
    f"  </div>"
    f"  {_sec_block('Summary', summary, plain_paragraph=True)}"
    f"  {_sec_block('Education', education)}"
    f"  {_sec_block('Experience', experience)}"
    f"  {_sec_block('Projects', projects)}"
    f"  {skills_html}"
    f"  {_sec_block('Certifications', certifications)}"
    f"  {_sec_block('Languages', languages, plain_paragraph=True)}"
    f"</div>"
  )


def build_styled_resume_pdf_bytes(
  style_name: str,
  name: str,
  contact: str,
  headline: str,
  summary: str,
  education: str,
  experience: str,
  projects: str,
  skills: str,
  links: str = "",
  certifications: str = "",
  languages: str = "",
) -> bytes:
  """Builds a crisp single-column ATS PDF resume matching the user's reference style."""
  cfg = RESUME_STYLES.get(style_name, RESUME_STYLES["Classic ATS"])
  r, g, b = cfg["accent_rgb"]
  dark = (0.067, 0.094, 0.153)
  muted = (0.22, 0.24, 0.29)
  left_x = 40
  right_x = 572

  # Command tuples: (kind, payload)
  items: list[tuple] = []
  items.append(("text", (name.strip() or "YOUR NAME").upper(), "/F2", 18, (r, g, b), left_x, 21))
  if headline.strip():
    items.append(("text", headline.strip(), "/F1", 9.5, dark, left_x, 12.5))
  if contact.strip():
    items.append(("text", contact.strip(), "/F1", 9, muted, left_x, 12))
  if links and links.strip():
    items.append(("underline_text", links.strip(), "/F1", 8.8, (r, g, b), left_x, 12))
  items.append(("spacer", 4))

  def _add_sec_header(title: str):
    items.append(("spacer", 6))
    items.append(("text", title.upper(), "/F2", 9.8, (r, g, b), left_x, 11.5))
    items.append(("rule", (r, g, b), 1.0))

  if summary and summary.strip():
    _add_sec_header("SUMMARY")
    for wline in textwrap.wrap(summary.strip(), width=98, break_long_words=True):
      items.append(("text", wline, "/F1", 9.0, dark, left_x, 11.5))

  for sec_title, body in [
    ("EDUCATION", education),
    ("EXPERIENCE", experience),
    ("PROJECTS", projects),
  ]:
    if body and body.strip():
      _add_sec_header(sec_title)
      for raw in body.strip().splitlines():
        ln = raw.strip()
        if not ln:
          continue
        if ln.startswith(("- ", "• ", "* ")):
          bullet_txt = ln[2:].strip()
          wrapped = textwrap.wrap(bullet_txt, width=92, break_long_words=True) or [""]
          for i, wl in enumerate(wrapped):
            prefix = "- " if i == 0 else "  "
            items.append(("text", f"{prefix}{wl}", "/F1", 8.8, dark, left_x + 8, 11.2))
        elif ln.lower().startswith("tech:"):
          tech_txt = ln[5:].strip()
          for wl in textwrap.wrap(tech_txt, width=96, break_long_words=True):
            items.append(("text", wl, "/F3", 8.4, muted, left_x, 10.6))
        else:
          left_part, right_part = _split_right_aligned(ln)
          if right_part:
            items.append(("row", left_part, right_part, 9.0, dark, 11.5))
          else:
            for wl in textwrap.wrap(left_part, width=95, break_long_words=True):
              items.append(("text", wl, "/F1", 8.9, dark, left_x, 11.2))

  if skills and skills.strip():
    _add_sec_header("TECHNICAL SKILLS")
    for raw in skills.strip().splitlines():
      ln = raw.strip()
      if not ln:
        continue
      if ":" in ln:
        cat, vals = ln.split(":", 1)
        items.append(("cat_row", f"{cat.strip()}:", f" {vals.strip()}", 8.8, dark, 11.3))
      else:
        for wl in textwrap.wrap(ln, width=96, break_long_words=True):
          items.append(("text", wl, "/F1", 8.8, dark, left_x, 11.3))

  if certifications and certifications.strip():
    _add_sec_header("CERTIFICATIONS")
    for raw in certifications.strip().splitlines():
      ln = raw.strip()
      if not ln:
        continue
      if ln.startswith(("- ", "• ", "* ")):
        ln = ln[2:].strip()
      wrapped = textwrap.wrap(ln, width=92, break_long_words=True) or [""]
      for i, wl in enumerate(wrapped):
        prefix = "- " if i == 0 else "  "
        items.append(("text", f"{prefix}{wl}", "/F1", 8.8, dark, left_x + 8, 11.2))

  if languages and languages.strip():
    _add_sec_header("LANGUAGES")
    for wl in textwrap.wrap(languages.strip(), width=96, break_long_words=True):
      items.append(("text", wl, "/F1", 8.9, dark, left_x, 11.3))

  # Render to PDF pages (Letter: 612 x 792)
  pages_cmds: list[list[str]] = []
  cur_cmds: list[str] = []
  y = 752

  def _flush_page():
    nonlocal cur_cmds, y
    if style_name == "Modern Purple":
      cur_cmds.insert(0, f"{r:.3f} {g:.3f} {b:.3f} rg 0 782 612 10 re f")
    elif style_name == "Minimalist Executive":
      cur_cmds.insert(0, f"{r:.3f} {g:.3f} {b:.3f} rg 22 30 4 732 re f")
    pages_cmds.append(cur_cmds)
    cur_cmds = []
    y = 752

  for item in items:
    kind = item[0]
    if y < 44:
      _flush_page()
    if kind == "spacer":
      y -= item[1]
    elif kind == "rule":
      col, width = item[1], item[2]
      cur_cmds.append(f"{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} RG {width:.2f} w {left_x} {y + 3} m {right_x} {y + 3} l S")
      y -= 8
    elif kind == "text":
      _, txt, font, sz, col, x_pos, lh = item
      esc = _pdf_escape(txt)
      cur_cmds.append(f"BT {font} {sz:.1f} Tf {col[0]:.3f} {col[1]:.3f} {col[2]:.3f} rg {x_pos} {y} Td ({esc}) Tj ET")
      y -= lh
    elif kind == "underline_text":
      _, txt, font, sz, col, x_pos, lh = item
      esc = _pdf_escape(txt)
      w_est = min(right_x - x_pos, _estimate_pdf_width(txt, sz, is_bold=False))
      cur_cmds.append(f"BT {font} {sz:.1f} Tf {col[0]:.3f} {col[1]:.3f} {col[2]:.3f} rg {x_pos} {y} Td ({esc}) Tj ET")
      cur_cmds.append(f"{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} RG 0.5 w {x_pos} {y - 1.5} m {x_pos + w_est:.1f} {y - 1.5} l S")
      y -= lh
    elif kind == "row":
      _, ltxt, rtxt, sz, col, lh = item
      lesc = _pdf_escape(ltxt)
      resc = _pdf_escape(rtxt)
      r_width = _estimate_pdf_width(rtxt, sz - 0.5, is_bold=False)
      rx = max(left_x + 220, right_x - r_width)
      cur_cmds.append(f"BT /F2 {sz:.1f} Tf {col[0]:.3f} {col[1]:.3f} {col[2]:.3f} rg {left_x} {y} Td ({lesc}) Tj ET")
      cur_cmds.append(f"BT /F1 {sz - 0.5:.1f} Tf {col[0]:.3f} {col[1]:.3f} {col[2]:.3f} rg {rx:.1f} {y} Td ({resc}) Tj ET")
      y -= lh
    elif kind == "cat_row":
      _, ctxt, vtxt, sz, col, lh = item
      full_line = f"{ctxt}{vtxt}"
      wrapped = textwrap.wrap(full_line, width=96, break_long_words=True) or [full_line]
      first = wrapped[0]
      if first.startswith(ctxt):
        rest = first[len(ctxt):]
        cesc = _pdf_escape(ctxt)
        resc = _pdf_escape(rest)
        cur_cmds.append(
          f"BT {col[0]:.3f} {col[1]:.3f} {col[2]:.3f} rg {left_x} {y} Td "
          f"/F2 {sz:.1f} Tf ({cesc}) Tj /F1 {sz:.1f} Tf ({resc}) Tj ET"
        )
      else:
        cur_cmds.append(f"BT /F1 {sz:.1f} Tf {col[0]:.3f} {col[1]:.3f} {col[2]:.3f} rg {left_x} {y} Td ({_pdf_escape(first)}) Tj ET")
      y -= lh
      for cont in wrapped[1:]:
        cur_cmds.append(f"BT /F1 {sz:.1f} Tf {col[0]:.3f} {col[1]:.3f} {col[2]:.3f} rg {left_x} {y} Td ({_pdf_escape(cont)}) Tj ET")
        y -= lh

  if cur_cmds or not pages_cmds:
    _flush_page()

  objects: list[bytes] = [
    b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    b"",
    b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
    b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>\nendobj\n",
  ]
  page_ids = []
  next_id = 6
  for p_cmds in pages_cmds:
    stream_bytes = "\n".join(p_cmds).encode("latin-1")
    cid, pid = next_id, next_id + 1
    next_id += 2
    objects.append(
      f"{cid} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
      + stream_bytes
      + b"\nendstream\nendobj\n"
    )
    objects.append(
      f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
      f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> /Contents {cid} 0 R >>\nendobj\n".encode("latin-1")
    )
    page_ids.append(pid)

  kids = " ".join(f"{pid} 0 R" for pid in page_ids)
  objects[1] = f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>\nendobj\n".encode("latin-1")

  buf = bytearray(b"%PDF-1.4\n")
  offsets = [0]
  for obj in objects:
    offsets.append(len(buf))
    buf.extend(obj)
  xref_pos = len(buf)
  buf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
  buf.extend(b"0000000000 65535 f \n")
  for off in offsets[1:]:
    buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
  buf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
  return bytes(buf)


# ---------------------------------------------------------------------------
# UI Formatting Helpers
# ---------------------------------------------------------------------------

def score_color(val):
  """Returns CSS class for score coloring."""
  try:
    v = float(val)
  except (ValueError, TypeError):
    return "col-yellow"
  if v >= 70:
    return "col-green"
  elif v >= 40:
    return "col-yellow"
  return "col-red"


def score_tier_badge(val) -> tuple[str, str]:
  """Returns (label, pill_css_class) for a 0-100 score."""
  try:
    v = float(val)
  except (ValueError, TypeError):
    return "Pending", "pill-plum"
  if v >= 75:
    return "Strong Alignment", "pill-green"
  if v >= 50:
    return "Moderate Alignment", "pill-amber"
  return "Developing Alignment", "pill-red"


def health_bar_html(label: str, pct: float, color: str = "#735384") -> str:
  pct_clamped = max(0.0, min(100.0, float(pct or 0)))
  return (
    f'<div class="health-bar-wrap">'
    f'  <div class="health-bar-head"><span>{html.escape(label)}</span><span>{pct_clamped:.1f}%</span></div>'
    f'  <div class="health-bar-track">'
    f'    <div class="health-bar-fill" style="width:{pct_clamped}%; background:{color};"></div>'
    f'  </div>'
    f'</div>'
  )


# ---------------------------------------------------------------------------
# Session State & Callbacks
# ---------------------------------------------------------------------------

ROLE_OPTIONS = ["(Optional — Search or Select Role)"] + [r.title() for r in ROLE_SKILL_DB.keys()] + ["Custom Role"]

DEFAULTS = {
  "active_nav": "Skill Analyzer",
  "resume_mode_val": "Upload Self-Made Resume",
  "rb_style_val": "Classic ATS",
  "rb_name_val": "",
  "rb_contact_val": "",
  "rb_links_val": "",
  "rb_headline_val": "",
  "rb_summary_val": "",
  "rb_edu_val": "",
  "rb_exp_val": "",
  "rb_proj_val": "",
  "rb_skills_val": "",
  "rb_certs_val": "",
  "rb_langs_val": "",
  "role_select_val": "(Optional — Search or Select Role)",
  "prev_role_select_val": "(Optional — Search or Select Role)",
  "target_role_val": "",
  "manual_skills_val": "",
  "jd_input_val": "",
  "github_input_val": "",
  "cfg_threshold": 0.65,
  "cfg_resume_weight": 0.60,
  "cfg_use_sbert": True,
  "analysis_payload": None,
}
for k, v in DEFAULTS.items():
  if k not in st.session_state:
    st.session_state[k] = v


def _reset_advanced_settings():
  st.session_state.cfg_threshold = 0.65
  st.session_state.cfg_resume_weight = 0.60
  st.session_state.cfg_use_sbert = True


def _fill_example_resume_builder():
  st.session_state.rb_style_val = "Classic ATS"
  st.session_state.rb_name_val = "SURYANSH AGRAWAL"
  st.session_state.rb_headline_val = "Computer Science Undergraduate | Full-Stack Development, Machine Learning & Generative AI"
  st.session_state.rb_contact_val = "Ghaziabad, India | suryanshagrawal54@gmail.com | 8602875863"
  st.session_state.rb_links_val = "GitHub | LinkedIn | Portfolio"
  st.session_state.rb_summary_val = (
    "Computer Science undergraduate who builds, deploys and debugs full-stack, database-backed and AI-powered "
    "applications in Python and JavaScript, from REST APIs and dashboards to machine learning pipelines."
  )
  st.session_state.rb_edu_val = (
    "SRM Institute of Science and Technology — B.Tech, Computer Science and Engineering | CGPA: 8.99/10 :: Aug 2023 - 2027\n"
    "Maharishi Vidya Mandir, Chhatarpur — Class X (CBSE) 68.66% | Class XII (CBSE) 77.4% :: 2020 & 2022"
  )
  st.session_state.rb_exp_val = (
    "Web Full Stack Developer Virtual Internship — AICTE, EduSkills | Remote :: Apr 2025 - Jun 2025\n"
    "- Completed a structured 10-week internship independently, building and shipping web features end-to-end.\n"
    "Frontend Development Intern — CollegePur :: 1 Month\n"
    "- Worked on an existing Next.js/React codebase, diagnosing and fixing routing, navigation and 404 issues."
  )
  st.session_state.rb_proj_val = (
    "MoSSGA — AI/ML Application :: GitHub\n"
    "Tech: Python, SBERT, Knowledge Graphs, XGBoost, Random Forest, FastAPI, React\n"
    "- Built a Python machine learning pipeline combining SBERT sentence embeddings and knowledge graphs with XGBoost.\n"
    "- Exposed the models through FastAPI REST endpoints consumed by a React frontend.\n"
    "CustomerPulse-AI — Customer Analytics Dashboard :: Live Demo | GitHub\n"
    "Tech: React.js, Vite, Tailwind CSS, Node.js, Express.js, Gemini API, Recharts\n"
    "- Built a full-stack dashboard with reusable React components and Node.js/Express REST APIs deployed on Vercel."
  )
  st.session_state.rb_skills_val = (
    "Languages: Python, JavaScript, C++, SQL\n"
    "Web & Backend: HTML5, CSS3, React.js, Next.js, Node.js, Express.js, FastAPI, REST APIs, Tailwind CSS\n"
    "Databases: MySQL, MongoDB\n"
    "Machine Learning & Data: Pandas, Scikit-learn, XGBoost, Random Forest, NLP (SBERT), Streamlit\n"
    "Cloud & Tools: Git, GitHub, Docker, Postman, Vercel, Render"
  )
  st.session_state.rb_certs_val = (
    "- Technology Job Simulation — Deloitte (Dec 2025)\n"
    "- Oracle Cloud Infrastructure Certified Generative AI Professional — Oracle University (Oct 2025)"
  )
  st.session_state.rb_langs_val = "English — Professional Working Proficiency | Hindi — Native Proficiency"


def _load_demo(role_select: str, custom_role: str, skills: str, github_user: str, jd: str):
  st.session_state.role_select_val = role_select
  st.session_state.prev_role_select_val = role_select
  st.session_state.target_role_val = custom_role
  st.session_state.manual_skills_val = skills
  st.session_state.github_input_val = github_user
  st.session_state.jd_input_val = jd
  st.session_state.active_nav = "Skill Analyzer"
  st.session_state.analysis_payload = None


def _clear_inputs():
  _load_demo("(Optional — Search or Select Role)", "", "", "", "")
  for rk in (
    "rb_name_val", "rb_contact_val", "rb_links_val", "rb_headline_val",
    "rb_summary_val", "rb_edu_val", "rb_exp_val", "rb_proj_val",
    "rb_skills_val", "rb_certs_val", "rb_langs_val",
  ):
    st.session_state[rk] = ""


def _sync_builder_from_analysis(payload: dict, force: bool = False):
  """Pre-fills the resume builder draft from the latest analysis results."""
  rep = (payload or {}).get("mossga_report") or {}
  ra = rep.get("resume_analysis") or {}
  role_val = (payload or {}).get("target_role") or ""
  skills_val = (payload or {}).get("parsed_skills") or []

  edu = [e for e in (ra.get("education") or []) if e != "No education details detected"]
  exp = [e for e in (ra.get("experience") or []) if e != "No experience details detected"]
  proj = [p for p in (ra.get("projects") or []) if p != "No project details detected"]

  if force or not st.session_state.rb_headline_val.strip():
    if role_val and role_val != "General":
      st.session_state.rb_headline_val = role_val
  if force or not st.session_state.rb_edu_val.strip():
    if edu:
      st.session_state.rb_edu_val = "\n".join(edu)
  if force or not st.session_state.rb_exp_val.strip():
    if exp:
      st.session_state.rb_exp_val = "\n".join(exp[:6])
  if force or not st.session_state.rb_proj_val.strip():
    if proj:
      st.session_state.rb_proj_val = "\n".join(proj[:6])
  if force or not st.session_state.rb_skills_val.strip():
    if skills_val:
      st.session_state.rb_skills_val = f"Technical Skills: {', '.join(skills_val)}"

  # Mirror into dialog widget keys so the popup shows freshly synced values
  for src_key, dlg_key in [
    ("rb_style_val", "dlg_rb_style"),
    ("rb_name_val", "dlg_rb_name"),
    ("rb_headline_val", "dlg_rb_headline"),
    ("rb_contact_val", "dlg_rb_contact"),
    ("rb_links_val", "dlg_rb_links"),
    ("rb_summary_val", "dlg_rb_summary"),
    ("rb_edu_val", "dlg_rb_edu"),
    ("rb_exp_val", "dlg_rb_exp"),
    ("rb_proj_val", "dlg_rb_proj"),
    ("rb_skills_val", "dlg_rb_skills"),
    ("rb_certs_val", "dlg_rb_certs"),
    ("rb_langs_val", "dlg_rb_langs"),
  ]:
    st.session_state[dlg_key] = st.session_state[src_key]


def _save_dialog_and_switch():
  """Callback executed before rerun so resume_mode_val updates cleanly before st.radio renders."""
  mapping = [
    ("dlg_rb_style", "rb_style_val"),
    ("dlg_rb_name", "rb_name_val"),
    ("dlg_rb_headline", "rb_headline_val"),
    ("dlg_rb_contact", "rb_contact_val"),
    ("dlg_rb_links", "rb_links_val"),
    ("dlg_rb_summary", "rb_summary_val"),
    ("dlg_rb_edu", "rb_edu_val"),
    ("dlg_rb_exp", "rb_exp_val"),
    ("dlg_rb_proj", "rb_proj_val"),
    ("dlg_rb_skills", "rb_skills_val"),
    ("dlg_rb_certs", "rb_certs_val"),
    ("dlg_rb_langs", "rb_langs_val"),
  ]
  for dlg_k, dst_k in mapping:
    if dlg_k in st.session_state:
      st.session_state[dst_k] = st.session_state[dlg_k]
  st.session_state["resume_mode_val"] = "Create Resume Here"


def _render_resume_builder_popup_body():
  """Body of the Improve & Create Your Resume popup dialog."""
  payload = st.session_state.analysis_payload or {}
  rep = payload.get("mossga_report") or {}
  fusion = rep.get("fusion_result") or {}
  gh_only = (fusion.get("validation_summary") or {}).get("github_only") or []
  missing_role = payload.get("missing_skills") or []
  gap_missing = [m.get("skill", "") for m in ((rep.get("gap_analysis") or {}).get("missing_with_severity") or []) if m.get("skill")]

  st.caption("Use `::` to right-align dates or links (e.g. `SRM Institute :: Aug 2023 - 2027`), `- ` for bullets, `Tech:` for italic stacks, and `Category: skills` for Technical Skills.")

  if gh_only or gap_missing or missing_role:
    hint_parts = []
    if gh_only:
      gh_chips = "".join(f'<span class="skill-badge-amber">{html.escape(s)}</span>' for s in gh_only[:10])
      hint_parts.append(f'<div style="margin-bottom:6px;"><b style="font-size:0.8rem; color:#92400e;">FOUND ON GITHUB (NOT YET IN RESUME):</b><br>{gh_chips}</div>')
    combined_missing = list(dict.fromkeys([m for m in gap_missing + missing_role if m]))
    if combined_missing:
      ms_chips = "".join(f'<span class="skill-badge-red">{html.escape(s)}</span>' for s in combined_missing[:10])
      hint_parts.append(f'<div><b style="font-size:0.8rem; color:#991b1b;">MISSING SKILLS TO WORK ON OR ADD (IF YOU KNOW THEM):</b><br>{ms_chips}</div>')
    st.markdown(f'<div class="glass-card" style="padding:12px 14px; margin-bottom:10px;">{"".join(hint_parts)}</div>', unsafe_allow_html=True)

  top_c1, top_c2, top_c3 = st.columns([1.8, 1.0, 1.0], gap="small")
  with top_c1:
    dlg_style = st.selectbox(
      "Resume Style",
      options=list(RESUME_STYLES.keys()),
      key="dlg_rb_style",
    )
  with top_c2:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("Sync Analysis", key="dlg_btn_sync", use_container_width=True, type="secondary"):
      _sync_builder_from_analysis(payload, force=True)
      st.rerun()
  with top_c3:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("Add GitHub Skills", key="dlg_btn_add_gh", use_container_width=True, type="secondary", disabled=not bool(gh_only)):
      existing_txt = st.session_state.get("dlg_rb_skills", "")
      existing_low = existing_txt.lower()
      new_items = [s for s in gh_only if s.lower() not in existing_low]
      if new_items:
        sep = "\n" if (existing_txt.strip() and ":" in existing_txt) else (", " if existing_txt.strip() else "")
        addition = f"From GitHub: {', '.join(new_items)}" if sep == "\n" else ", ".join(new_items)
        st.session_state["dlg_rb_skills"] = f"{existing_txt.strip()}{sep}{addition}"
      st.rerun()

  n_c, h_c = st.columns(2, gap="small")
  with n_c:
    dlg_name = st.text_input("Full Name", key="dlg_rb_name", placeholder="e.g. SURYANSH AGRAWAL")
  with h_c:
    dlg_headline = st.text_input("Headline / Subtitle", key="dlg_rb_headline", placeholder="Computer Science Undergraduate | Full-Stack & ML")

  c_c, l_c = st.columns(2, gap="small")
  with c_c:
    dlg_contact = st.text_input("Location | Email | Phone", key="dlg_rb_contact", placeholder="City, India | email@example.com | 9876543210")
  with l_c:
    dlg_links = st.text_input("Profile Links", key="dlg_rb_links", placeholder="GitHub | LinkedIn | Portfolio")

  dlg_summary = st.text_area("Summary", key="dlg_rb_summary", height=70, placeholder="2-3 crisp lines summarizing your strengths and role focus...")

  e_c, p_c = st.columns(2, gap="small")
  with e_c:
    dlg_edu = st.text_area("Education", key="dlg_rb_edu", height=85, placeholder="University — Degree | CGPA :: Aug 2023 - 2027")
  with p_c:
    dlg_exp = st.text_area("Experience / Internships", key="dlg_rb_exp", height=85, placeholder="Role — Company :: Apr 2025 - Jun 2025\n- Bullet point")

  dlg_proj = st.text_area("Projects", key="dlg_rb_proj", height=95, placeholder="Project Name — Subtitle :: Live Demo | GitHub\nTech: React, Node.js\n- Bullet point")
  dlg_skills = st.text_area("Technical Skills (one category per line or comma-separated)", key="dlg_rb_skills", height=95, placeholder="Languages: Python, JavaScript, C++, SQL\nWeb & Backend: React.js, Node.js, FastAPI")

  ct_c, lg_c = st.columns(2, gap="small")
  with ct_c:
    dlg_certs = st.text_area("Certifications (Optional)", key="dlg_rb_certs", height=72, placeholder="- Certification Name — Issuer (Date)")
  with lg_c:
    dlg_langs = st.text_input("Languages (Optional)", key="dlg_rb_langs", placeholder="English — Professional | Hindi — Native")

  # Save non-widget-keyed fields back; rb_style_val is synced on Save via _save_dialog_and_switch callback
  st.session_state.rb_name_val = dlg_name
  st.session_state.rb_headline_val = dlg_headline
  st.session_state.rb_contact_val = dlg_contact
  st.session_state.rb_links_val = dlg_links
  st.session_state.rb_summary_val = dlg_summary
  st.session_state.rb_edu_val = dlg_edu
  st.session_state.rb_exp_val = dlg_exp
  st.session_state.rb_proj_val = dlg_proj
  st.session_state.rb_skills_val = dlg_skills
  st.session_state.rb_certs_val = dlg_certs
  st.session_state.rb_langs_val = dlg_langs

  with st.expander("Live Styled Resume Preview", expanded=True):
    st.markdown(
      render_styled_resume_preview(
        dlg_style, dlg_name, dlg_contact, dlg_headline, dlg_summary, dlg_edu, dlg_exp, dlg_proj, dlg_skills,
        links=dlg_links, certifications=dlg_certs, languages=dlg_langs,
      ),
      unsafe_allow_html=True,
    )

  btn_c1, btn_c2 = st.columns(2, gap="small")
  with btn_c1:
    improved_pdf = build_styled_resume_pdf_bytes(
      dlg_style, dlg_name, dlg_contact, dlg_headline, dlg_summary, dlg_edu, dlg_exp, dlg_proj, dlg_skills,
      links=dlg_links, certifications=dlg_certs, languages=dlg_langs,
    )
    safe_fname = (dlg_name.strip() or "improved_resume").lower().replace(" ", "_")
    st.download_button(
      f"Download Improved PDF ({dlg_style})",
      data=improved_pdf,
      file_name=f"{safe_fname}_{dlg_style.lower().replace(' ', '_')}.pdf",
      mime="application/pdf",
      key="dlg_dl_improved_pdf",
      use_container_width=True,
    )
  with btn_c2:
    st.button(
      "Save & Use in Builder",
      key="dlg_btn_save_use",
      type="primary",
      use_container_width=True,
      on_click=_save_dialog_and_switch,
    )


if hasattr(st, "dialog"):
  @st.dialog("Improve & Create Your Resume", width="large")
  def open_resume_builder_dialog():
    _render_resume_builder_popup_body()
else:
  def open_resume_builder_dialog():
    with st.expander("Improve & Create Your Resume", expanded=True):
      _render_resume_builder_popup_body()


# ---------------------------------------------------------------------------
# Sidebar: Navigation, Try a Demo & Collapsed Advanced Settings
# ---------------------------------------------------------------------------

NAV_ITEMS = [
  ("Skill Analyzer", "Skill Analyzer"),
  ("Skill Map", "Skill Map"),
  ("How It Works", "How It Works"),
  ("System Status", "System Status"),
]

with st.sidebar:
  st.markdown(f"""
  <div style="display:flex; align-items:center; gap:11px; padding:4px 2px 12px 2px; border-bottom:1px solid #ede8f4; margin-bottom:10px;">
    <div style="width:36px; height:36px; border-radius:10px; background:linear-gradient(135deg,#735384,#8d6ca0); display:flex; align-items:center; justify-content:center; font-size:1rem; color:#ffffff; font-weight:800; flex-shrink:0;">M</div>
    <div>
      <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.08rem; font-weight:800; color:#1a1523; line-height:1.1;">MoSSGA Pro</div>
      <div style="font-size:0.72rem; color:#5b5568; font-weight:600;">{TAGLINE}</div>
    </div>
  </div>
  """, unsafe_allow_html=True)

  st.markdown('<div class="sidebar-section-title">Navigation</div>', unsafe_allow_html=True)
  for page_key, page_label in NAV_ITEMS:
    is_active = st.session_state.active_nav == page_key
    if st.button(
      page_label,
      key=f"nav_{page_key}",
      use_container_width=True,
      type="primary" if is_active else "secondary",
    ):
      st.session_state.active_nav = page_key
      st.rerun()

  st.markdown('<div class="sidebar-section-title">Try a Demo</div>', unsafe_allow_html=True)
  st.caption("Select a sample profile to auto-fill the inputs:")

  st.button(
    "Machine Learning Engineer",
    key="demo_ml",
    use_container_width=True,
    type="secondary",
    on_click=_load_demo,
    args=(
      "Ml Engineer",
      "Machine Learning Engineer",
      "Python, PyTorch, Scikit-learn, SQL, Docker, MLOps, NLP",
      "suryanshagrawal21",
      "Seeking a Machine Learning Engineer proficient in Python, PyTorch, Scikit-learn, Docker, Kubernetes, and MLOps to build and deploy production AI models.",
    ),
  )

  st.button(
    "Full Stack Developer",
    key="demo_fs",
    use_container_width=True,
    type="secondary",
    on_click=_load_demo,
    args=(
      "Full Stack Developer",
      "Full Stack Developer",
      "JavaScript, TypeScript, React, Node.js, Express, PostgreSQL, Git, Docker",
      "suryanshagrawal21",
      "Looking for a Full Stack Developer skilled in React, Node.js, TypeScript, PostgreSQL, REST APIs, CI/CD, and Docker to build scalable web applications.",
    ),
  )

  st.button(
    "Data Scientist",
    key="demo_ds",
    use_container_width=True,
    type="secondary",
    on_click=_load_demo,
    args=(
      "Data Scientist",
      "Data Scientist",
      "Python, SQL, Pandas, NumPy, Statistics, Machine Learning, Data Visualization",
      "suryanshagrawal21",
      "Data Scientist required with strong skills in Python, SQL, Pandas, Statistics, TensorFlow, and Machine Learning.",
    ),
  )

  st.markdown('<div class="sidebar-section-title">Configuration</div>', unsafe_allow_html=True)
  with st.expander("⚙️ Advanced Settings", expanded=False):
    st.caption("Default values match the submitted research parameters.")
    semantic_threshold = st.slider(
      "Skill Matching Strictness",
      min_value=0.50,
      max_value=0.95,
      step=0.05,
      key="cfg_threshold",
      help="Controls how closely two skill names must relate semantically (default: 0.65). Higher values are stricter.",
    )
    resume_weight = st.slider(
      "Resume Importance",
      min_value=0.10,
      max_value=0.90,
      step=0.10,
      key="cfg_resume_weight",
      help="Controls how much weight is given to skills found in your resume versus GitHub projects (default: 0.60 / 60%).",
    )
    github_weight = round(1.0 - resume_weight, 2)
    st.markdown(
      f"<div style='font-size:0.8rem; color:#4a4458; background:#ffffff; border:1px solid #e6dff0; border-radius:8px; padding:8px 10px; margin-bottom:8px;'>"
      f"<b>Resume Importance:</b> {int(round(resume_weight * 100))}%<br>"
      f"<b>GitHub Importance:</b> {int(round(github_weight * 100))}%<br>"
      f"<span style='font-size:0.74rem; color:#6b6578;'>GitHub Importance balances Resume Importance automatically.</span>"
      f"</div>",
      unsafe_allow_html=True,
    )
    use_sbert = st.checkbox(
      "Use Deep Semantic Matching (SBERT)",
      key="cfg_use_sbert",
      help="Uses Sentence-BERT embeddings to compare full resume and job description meaning alongside keyword TF-IDF.",
    )
    st.button(
      "Reset to Default Settings",
      key="btn_reset_defaults",
      use_container_width=True,
      type="secondary",
      on_click=_reset_advanced_settings,
    )


# ---------------------------------------------------------------------------
# Top Workspace Bar & Real Overall Readiness Check
# ---------------------------------------------------------------------------

active_page = st.session_state.active_nav
readiness = check_system_readiness()
status_cls = "status-ready" if readiness["overall_ready"] else "status-degraded"
dot_cls = "status-dot-green" if readiness["overall_ready"] else "status-dot-amber"
status_txt = "System Ready" if readiness["overall_ready"] else "Partial Readiness"

st.markdown(f"""
<header class="mossga-topbar">
  <div class="topbar-left">
    <div class="brand-logo-mark">M</div>
    <div>
      <div class="topbar-crumb">{html.escape(active_page)}</div>
      <div class="topbar-title">MoSSGA Pro <span class="brand-badge">{TAGLINE}</span></div>
    </div>
  </div>
  <div class="nav-right">
    <div class="{status_cls}" title="Checks whether core NLP, Skill Connections graph, and scoring modules are loaded.">
      <span class="{dot_cls}"></span>
      {status_txt}
    </div>
    <a href="https://github.com/suryanshagrawal21/MoSSGA" target="_blank" class="nav-gh-btn">
      GitHub Repository
    </a>
  </div>
</header>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# VIEW 2: Skill Map (formerly Skill Graph)
# ---------------------------------------------------------------------------

def render_skill_map_view():
  st.markdown("""
  <div class="glass-card">
    <span class="hero-badge">SKILL CONNECTIONS &amp; ROLE BENCHMARKS</span>
    <h2 style="margin:8px 0 4px 0;">Skill Map &amp; Role Benchmarks</h2>
    <p style="color:#4a4458; margin:0; font-size:0.93rem;">
      Explore prerequisite skill connections and see typical foundational, intermediate, and advanced skills for common tech roles.
    </p>
  </div>
  """, unsafe_allow_html=True)

  tab_ont1, tab_ont2 = st.tabs(["Role Skill Benchmarks", "Skill Connections & Prerequisites"])

  with tab_ont1:
    selected_role = st.selectbox(
      "Select a Role to Explore",
      options=list(ROLE_SKILL_DB.keys()),
      format_func=lambda r: r.title(),
    )

    role_data = ROLE_SKILL_DB[selected_role]
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
      with st.container(border=True):
        st.markdown("#### Core Foundations")
        badges = "".join(f'<span class="skill-badge-green">{html.escape(s.title())}</span>' for s in role_data.get("core", []))
        st.markdown(badges or "*None listed*", unsafe_allow_html=True)
    with c2:
      with st.container(border=True):
        st.markdown("#### Intermediate Applied")
        badges = "".join(f'<span class="skill-badge-blue">{html.escape(s.title())}</span>' for s in role_data.get("intermediate", []))
        st.markdown(badges or "*None listed*", unsafe_allow_html=True)
    with c3:
      with st.container(border=True):
        st.markdown("#### Advanced & Architecture")
        badges = "".join(f'<span class="skill-badge">{html.escape(s.title())}</span>' for s in role_data.get("advanced", []))
        st.markdown(badges or "*None listed*", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    role_counts = pd.DataFrame([
      {"Tier": "Core Foundations", "Skills": len(role_data.get("core", []))},
      {"Tier": "Intermediate Applied", "Skills": len(role_data.get("intermediate", []))},
      {"Tier": "Advanced & Architecture", "Skills": len(role_data.get("advanced", []))},
    ])
    fig_bench = px.bar(
      role_counts,
      x="Tier",
      y="Skills",
      color="Tier",
      color_discrete_map={
        "Core Foundations": "#059669",
        "Intermediate Applied": "#2563eb",
        "Advanced & Architecture": "#735384",
      },
    )
    plotly_light_layout(fig_bench, height=310, title=f"Skill Tier Distribution — {selected_role.title()}")
    fig_bench.update_layout(showlegend=False)
    st.plotly_chart(fig_bench, use_container_width=True)

  with tab_ont2:
    kg = SkillKnowledgeGraph()
    m1, m2, m3 = st.columns(3)
    m1.metric("Skill Nodes", kg.graph.number_of_nodes())
    m2.metric("Connection Edges", kg.graph.number_of_edges())
    m3.metric("Skill Categories", len({v.get("type", "skill") for v in SKILL_TAXONOMY.values()}))

    selected_skill = st.selectbox(
      "Select a Skill to View Prerequisites & Related Skills",
      options=sorted(list(SKILL_TAXONOMY.keys())),
      format_func=lambda s: s.title(),
    )

    tax_info = SKILL_TAXONOMY[selected_skill]
    prereqs = tax_info.get("prerequisites", [])
    related = tax_info.get("related", [])
    sk_type = tax_info.get("type", "concept").title()

    prereq_badges = (
      "".join(f'<span class="skill-badge-red">{html.escape(p.title())}</span>' for p in prereqs)
      if prereqs
      else '<span style="color:#5b5568; font-size:0.88rem;">No strict prerequisites listed — foundational skill</span>'
    )
    related_badges = (
      "".join(f'<span class="skill-badge">{html.escape(r.title())}</span>' for r in related)
      if related
      else '<span style="color:#5b5568; font-size:0.88rem;">No direct related links listed</span>'
    )

    st.markdown(f"""
    <div class="glass-card" style="margin-top:0.8rem;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <h3 style="margin:0;">{html.escape(selected_skill.title())}</h3>
        <span class="mode-badge mode-full">{html.escape(sk_type)}</span>
      </div>
      <hr style="border-color:#ede8f4; margin:12px 0;" />
      <div style="margin-bottom:12px;">
        <div style="font-weight:700; color:#991b1b; margin-bottom:6px; font-size:0.88rem;">Recommended Prerequisites</div>
        {prereq_badges}
      </div>
      <div>
        <div style="font-weight:700; color:#5e3d70; margin-bottom:6px; font-size:0.88rem;">Related Technologies</div>
        {related_badges}
      </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# VIEW 3: How It Works (Simple Explanation + Technical Research Methodology)
# ---------------------------------------------------------------------------

def render_how_it_works_view():
  st.markdown(f"""
  <div class="glass-card">
    <span class="hero-badge">B.TECH RESEARCH METHODOLOGY</span>
    <h2 style="margin:8px 0 4px 0;">{RESEARCH_PROJECT_TITLE}</h2>
    <p style="color:#4a4458; margin:0; font-size:0.93rem;">
      Learn how MoSSGA Pro evaluates resumes, GitHub code, and job descriptions in plain language and technical detail.
    </p>
  </div>
  """, unsafe_allow_html=True)

  hw_tab1, hw_tab2 = st.tabs(["Simple Explanation", "Technical Details & Research Methodology"])

  with hw_tab1:
    simple_steps = [
      ("1. Read Your Resume & GitHub", "MoSSGA extracts text and sections (education, experience, projects, skills) from your PDF or DOCX resume, and inspects your public GitHub repositories for languages, topics, and project details.", "#2563eb"),
      ("2. Match Skill Meanings (Not Just Exact Words)", "Instead of failing when a resume says 'ML' and a job asks for 'Machine Learning', the Skill Match layer compares skill meanings using Sentence-BERT embeddings and common synonyms.", "#735384"),
      ("3. Combine Resume & GitHub Signals", "Skills backed by both your resume and GitHub code receive higher confidence. Skills found only on GitHub are flagged so you remember to add them to your resume.", "#9333ea"),
      ("4. Check Skill Connections", "Using a Skill Connections map, MoSSGA checks whether a missing job skill also depends on foundational skills (for example, Python before Machine Learning).", "#db2777"),
      ("5. Build Your Score & Learning Plan", "The scoring engine combines Skill Match, Skill Connections coverage, and a gap-severity predictor to compute your Overall Match Score and suggest What to Learn Next.", "#059669"),
    ]
    for title, desc, color in simple_steps:
      st.markdown(f"""
      <div class="glass-card" style="border-left:4px solid {color}; padding:15px 18px;">
        <h4 style="margin:0 0 6px 0;">{html.escape(title)}</h4>
        <p style="color:#4a4458; font-size:0.9rem; margin:0;">{html.escape(desc)}</p>
      </div>
      """, unsafe_allow_html=True)

  with hw_tab2:
    st.markdown("""
    <div class="glass-card">
      <h3 style="margin-top:0;">Hybrid Tripartite Scoring Formula</h3>
      <p style="margin-bottom:8px;">
        The backend combines three signals into the <b>Overall Match Score</b> (<code>src/hybrid_scorer.py</code>):
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.latex(r"\text{Final Score} = (0.4 \times \text{Semantic Score}) + (0.3 \times \text{Graph Score}) + (0.3 \times \text{ML Prediction Component})")

    stages = [
      (
        "Stage 1: Multi-Modal Ingestion & NLP",
        "pdfminer.six + python-docx + spaCy (en_core_web_sm) + GitHub REST API",
        "Extracts resume text and sections alongside public GitHub repository languages, topics, descriptions, stars, forks, and complexity metrics. Cleans and lemmatizes text with spaCy while extracting curated skills via whole-word regex matching.",
        "#2563eb",
      ),
      (
        "Stage 2: Semantic Matching (SBERT)",
        "Sentence-BERT all-MiniLM-L6-v2 (384-dimensional embeddings) + Alias Resolution",
        "Resolves abbreviations via SKILL_ALIASES and computes cosine similarity between embedded candidate skills and job description requirements, plus optional full-document TF-IDF and SBERT cosine similarity.",
        "#735384",
      ),
      (
        "Stage 3: Cross-Modal Fusion",
        "Multi-Source Confidence Weighting (Default: Resume 0.60, GitHub 0.40)",
        "Computes confidence scores per skill: min(w_resume + w_github, 1.0) when verified by both sources, w_resume × 0.80 for resume-only skills, and w_github × 0.75 for GitHub-only skills.",
        "#9333ea",
      ),
      (
        "Stage 4: Skill Connections (Knowledge Graph)",
        "NetworkX DiGraph Ontology (SKILL_TAXONOMY)",
        "Scores exact matches (1.0) and partial credit (0.5) when prerequisite or related skills exist in the graph, and traverses incoming prerequisite edges to explain missing foundations.",
        "#db2777",
      ),
      (
        "Stage 5: ML Gap Severity Regressor",
        "XGBoost Regressor (n_estimators=50, max_depth=3)",
        "Takes 4 normalized features [semantic_score, graph_score, norm_missing, norm_total] to predict gap severity in [0, 1], converted to an ML component score via (1.0 - severity_prediction) × 100.",
        "#059669",
      ),
    ]
    for title, subtitle, desc, color in stages:
      st.markdown(f"""
      <div class="glass-card" style="border-left:4px solid {color}; padding:15px 18px;">
        <h4 style="margin:0;">{html.escape(title)}</h4>
        <div style="color:{color}; font-size:0.86rem; font-weight:700; margin:5px 0;">{html.escape(subtitle)}</div>
        <p style="color:#4a4458; font-size:0.88rem; margin:0;">{html.escape(desc)}</p>
      </div>
      """, unsafe_allow_html=True)

    st.markdown("### Architectural Comparison")
    comp_df = pd.DataFrame([
      {"Dimension": "Skill Matching", "Traditional Keyword ATS": "Exact string matches only", "MoSSGA Research Pipeline": "Canonical alias normalization + 384d SBERT cosine similarity"},
      {"Dimension": "Evidence Source", "Traditional Keyword ATS": "Resume text only", "MoSSGA Research Pipeline": "Cross-modal fusion of resume text and GitHub repositories"},
      {"Dimension": "Skill Dependencies", "Traditional Keyword ATS": "Flat list of keywords", "MoSSGA Research Pipeline": "Directed Knowledge Graph tracks prerequisites & related skills"},
      {"Dimension": "Score Calibration", "Traditional Keyword ATS": "Simple keyword count ratio", "MoSSGA Research Pipeline": "Weighted Semantic (0.4) + Graph (0.3) + XGBoost ML (0.3)"},
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("### Research Evaluation Context & Limitations")
    st.markdown("""
    <div class="glass-card">
      <ul style="margin:0; padding-left:1.2rem; line-height:1.65;">
        <li><b>Experimental Benchmark (<code>evaluate_hybrid.py</code>):</b> Evaluated across 20 simulated candidate profiles (5 base skill combinations) comparing SBERT-only matching against the Hybrid scorer. The hybrid score penalizes missing foundational prerequisites while giving partial graph credit for adjacent skills.</li>
        <li><b>Curated Extraction Scope:</b> Skill extraction relies on the curated <code>COMMON_SKILLS</code> dictionary and <code>SKILL_TAXONOMY</code> ontology; emerging or niche domain skills outside these lists may not be captured automatically.</li>
        <li><b>ML Severity Model Training:</b> If no custom trained model is supplied at <code>data/ml_model.pkl</code>, the XGBoost regressor initializes using deterministic synthetic training data (<code>seed=42</code>) to model expected gap-severity behavior.</li>
        <li><b>Interpretation Caveat:</b> Match scores summarize text and repository overlap against the pasted job description; they are <b>not</b> a hiring probability, and undetected skills do not prove a candidate lacks them.</li>
      </ul>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# VIEW 4: System Status (Detailed Technical Indicators & Live Checks)
# ---------------------------------------------------------------------------

def render_system_status_view():
  st.markdown("""
  <div class="glass-card">
    <span class="hero-badge">DIAGNOSTICS &amp; COMPONENT HEALTH</span>
    <h2 style="margin:8px 0 4px 0;">System Status</h2>
    <p style="color:#4a4458; margin:0; font-size:0.93rem;">
      Real-time availability of MoSSGA's NLP pipeline, semantic model, skill graph, ML scorer, and environment settings.
    </p>
  </div>
  """, unsafe_allow_html=True)

  r = check_system_readiness()
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("spaCy NLP Core", "Loaded" if r["spacy_ready"] else "Unavailable", "en_core_web_sm")
  c2.metric("Skill Connections Graph", "Loaded" if r["graph_ready"] else "Empty", f"{r['graph_nodes']} nodes / {r['graph_edges']} edges")
  c3.metric("ML Gap Regressor", "Ready" if r["ml_ready"] else "Unavailable", "XGBoost Regressor")
  c4.metric("SBERT Encoder", "Cached" if r["sbert_cached"] else "Loads on Run", "all-MiniLM-L6-v2 (384d)")

  st.markdown("<br>", unsafe_allow_html=True)
  with st.container(border=True):
    st.markdown("### Run Live Semantic Inference Check")
    st.caption("Tests loading and running Sentence-BERT similarity on a sample skill phrase pair.")
    if st.button("Run Live Semantic Check", type="primary"):
      t0 = time.time()
      test_score = calculate_sbert_similarity(
        ["Python developer machine learning"],
        "Python software engineer machine learning",
      )[0]
      elapsed = (time.time() - t0) * 1000
      if test_score > 0:
        st.success(f"Semantic check completed in {elapsed:.1f} ms — Cosine score: {test_score:.4f}")
      else:
        st.warning(f"SBERT model could not be loaded (completed in {elapsed:.1f} ms). Exact & alias matching remain active as fallback.")

  st.markdown("<br>", unsafe_allow_html=True)
  st.markdown("### Runtime Environment")
  gh_token = os.environ.get("GITHUB_TOKEN")
  env_df = pd.DataFrame([
    {"Setting": "PORT", "Observed Value": os.environ.get("PORT", "8501 (Default)"), "Purpose": "Server listening port"},
    {"Setting": "GITHUB_TOKEN", "Observed Value": "Configured" if gh_token else "Not Set (public 60 req/hr limit)", "Purpose": "GitHub REST API rate-limit header"},
    {"Setting": "HF_HUB_DISABLE_SYMLINKS_WARNING", "Observed Value": os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING", "1 (Enabled)"), "Purpose": "Suppresses symlink warnings on Windows"},
  ])
  st.dataframe(env_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Navigation Dispatcher
# ---------------------------------------------------------------------------

if active_page == "Skill Map":
  render_skill_map_view()
  st.stop()
elif active_page == "How It Works":
  render_how_it_works_view()
  st.stop()
elif active_page == "System Status":
  render_system_status_view()
  st.stop()


# ---------------------------------------------------------------------------
# VIEW 1: Skill Analyzer (Homepage & Results)
# ---------------------------------------------------------------------------

st.markdown(f"""
<div class="hero-compact">
  <span class="hero-badge">{TAGLINE.upper()}</span>
  <h1 class="hero-h1">Know Your Skills. Bridge the Gap.</h1>
  <p class="hero-desc">
    Analyze your resume and GitHub projects, discover how well you match your desired job, and identify the skills you need to improve.
  </p>
  <div class="research-note">
    <span><b>Research Project:</b> {RESEARCH_PROJECT_TITLE}</span>
    <span>·</span>
    <span>Uses Sentence-BERT embeddings, spaCy NLP, Cross-Modal Fusion, Skill Connections graph, and XGBoost scoring.</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Structured 2-Column Input Workspace ───────────────────────────────────
st.caption("Provide at least one input below. For the most complete report, upload your resume and paste a job description.")

in_left, in_right = st.columns([1.0, 1.08], gap="large")

with in_left:
  with st.container(border=True):
    st.markdown('<div class="input-section-title">1 · Your Resume <span class="req-tag">Optional · Recommended</span></div>', unsafe_allow_html=True)
    resume_mode = st.radio(
      "Choose Resume Input Method",
      options=["Upload Self-Made Resume", "Create Resume Here"],
      key="resume_mode_val",
      horizontal=True,
      help="Upload your own PDF/DOCX resume or create a styled resume directly inside MoSSGA Pro.",
    )

    uploaded_files = None
    built_resume_text = ""

    if resume_mode == "Upload Self-Made Resume":
      uploaded_files = st.file_uploader(
        "Upload Your Resume (PDF or DOCX)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Upload one or more text-based PDF or DOCX resumes to extract skills, education, experience, and projects.",
      )
      if uploaded_files:
        file_pills = "".join(
          f'<div class="check-row"><span><b>{html.escape(f.name)}</b></span>'
          f'<span class="kpi-pill pill-green">{max(1, round(f.size / 1024))} KB</span></div>'
          for f in uploaded_files
        )
        st.markdown(file_pills, unsafe_allow_html=True)
    else:
      st.caption("Build your resume here in your preferred style, preview or download the PDF, and analyze it immediately.")
      sb_c1, sb_c2 = st.columns([1.8, 1.0], gap="small")
      with sb_c1:
        rb_style = st.selectbox(
          "Resume Style",
          options=list(RESUME_STYLES.keys()),
          key="rb_style_val",
          help="Choose the visual template used for the live preview and PDF download.",
        )
      with sb_c2:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        st.button(
          "Fill Sample Resume",
          key="btn_fill_sample_resume",
          use_container_width=True,
          type="secondary",
          on_click=_fill_example_resume_builder,
        )
      st.caption(RESUME_STYLES[rb_style]["desc"])

      r_n, r_h = st.columns(2, gap="small")
      with r_n:
        rb_name = st.text_input("Full Name", value=st.session_state.rb_name_val, placeholder="e.g. SURYANSH AGRAWAL")
      with r_h:
        rb_headline = st.text_input("Headline / Subtitle", value=st.session_state.rb_headline_val, placeholder="e.g. CS Undergraduate | Full-Stack & ML")
      r_c, r_l = st.columns(2, gap="small")
      with r_c:
        rb_contact = st.text_input("Location | Email | Phone", value=st.session_state.rb_contact_val, placeholder="City, India | email@example.com | Phone")
      with r_l:
        rb_links = st.text_input("Profile Links", value=st.session_state.rb_links_val, placeholder="GitHub | LinkedIn | Portfolio")
      rb_summary = st.text_area("Summary", value=st.session_state.rb_summary_val, height=68, placeholder="2-3 lines summarizing your background and career focus...")
      rb_edu = st.text_area("Education", value=st.session_state.rb_edu_val, height=68, placeholder="University — Degree | CGPA :: Aug 2023 - 2027")
      rb_exp = st.text_area("Experience / Internships", value=st.session_state.rb_exp_val, height=78, placeholder="Role — Company :: Apr 2025 - Jun 2025\n- Bullet point")
      rb_proj = st.text_area("Projects", value=st.session_state.rb_proj_val, height=84, placeholder="Project Name — Subtitle :: Live Demo | GitHub\nTech: React, Node.js\n- Bullet point")
      rb_skills = st.text_area("Technical Skills (one category per line or comma-separated)", value=st.session_state.rb_skills_val, height=84, placeholder="Languages: Python, JavaScript, C++, SQL\nWeb & Backend: React.js, Node.js, FastAPI")
      rb_certs = st.text_area("Certifications (Optional)", value=st.session_state.rb_certs_val, height=66, placeholder="- Certification Name — Issuer (Date)")
      rb_langs = st.text_input("Languages (Optional)", value=st.session_state.rb_langs_val, placeholder="English — Professional | Hindi — Native")

      st.session_state.rb_name_val = rb_name
      st.session_state.rb_headline_val = rb_headline
      st.session_state.rb_contact_val = rb_contact
      st.session_state.rb_links_val = rb_links
      st.session_state.rb_summary_val = rb_summary
      st.session_state.rb_edu_val = rb_edu
      st.session_state.rb_exp_val = rb_exp
      st.session_state.rb_proj_val = rb_proj
      st.session_state.rb_skills_val = rb_skills
      st.session_state.rb_certs_val = rb_certs
      st.session_state.rb_langs_val = rb_langs

      built_resume_text = build_resume_text_from_builder(
        rb_name, rb_contact, rb_headline, rb_summary, rb_edu, rb_exp, rb_proj, rb_skills,
        links=rb_links, certifications=rb_certs, languages=rb_langs,
      )

      if built_resume_text.strip():
        with st.expander("Preview & Download Your Styled Resume", expanded=True):
          st.markdown(
            render_styled_resume_preview(
              rb_style, rb_name, rb_contact, rb_headline, rb_summary, rb_edu, rb_exp, rb_proj, rb_skills,
              links=rb_links, certifications=rb_certs, languages=rb_langs,
            ),
            unsafe_allow_html=True,
          )
          st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
          styled_pdf = build_styled_resume_pdf_bytes(
            rb_style, rb_name, rb_contact, rb_headline, rb_summary, rb_edu, rb_exp, rb_proj, rb_skills,
            links=rb_links, certifications=rb_certs, languages=rb_langs,
          )
          safe_fname = (rb_name.strip() or "custom_resume").lower().replace(" ", "_")
          st.download_button(
            f"Download Styled Resume PDF ({rb_style})",
            data=styled_pdf,
            file_name=f"{safe_fname}_{rb_style.lower().replace(' ', '_')}.pdf",
            mime="application/pdf",
            key="dl_styled_resume_pdf",
            use_container_width=True,
          )

    st.markdown('<div class="input-section-title" style="margin-top:0.75rem;">2 · Your GitHub Profile <span class="req-tag">Optional</span></div>', unsafe_allow_html=True)
    github_input = st.text_input(
      "Your GitHub Profile",
      value=st.session_state.github_input_val,
      placeholder="e.g. suryanshagrawal21 or https://github.com/username",
      help="Public repositories are scanned for programming languages, topics, and project complexity.",
    )

    st.markdown('<div class="input-section-title" style="margin-top:0.75rem;">Additional Skills <span class="req-tag">Optional</span></div>', unsafe_allow_html=True)
    manual_skills = st.text_input(
      "List Additional Skills (Comma-Separated)",
      value=st.session_state.manual_skills_val,
      placeholder="e.g. Python, SQL, Docker, React, PyTorch",
      help="Helpful if you want to test skills not currently written on your resume.",
    )

with in_right:
  with st.container(border=True):
    st.markdown('<div class="input-section-title">3 · Desired Job Role <span class="req-tag">Optional</span></div>', unsafe_allow_html=True)
    selected_role_opt = st.selectbox(
      "Search or Select Desired Job Role",
      options=ROLE_OPTIONS,
      key="role_select_val",
      help="Start typing to search standard benchmark roles, or choose 'Custom Role' to enter any job title.",
    )

    if selected_role_opt != st.session_state.prev_role_select_val:
      st.session_state.prev_role_select_val = selected_role_opt
      if selected_role_opt == "Custom Role":
        st.session_state.target_role_val = ""
      elif selected_role_opt == "(Optional — Search or Select Role)":
        st.session_state.target_role_val = ""
      else:
        st.session_state.target_role_val = selected_role_opt

    target_role = st.text_input(
      "Role Title (Refine or Enter Custom Title)",
      value=st.session_state.target_role_val,
      placeholder="e.g. Machine Learning Engineer, Full Stack Developer",
      help="Used to benchmark missing role foundations and generate your learning roadmap.",
    )

    st.markdown('<div class="input-section-title" style="margin-top:0.75rem;">4 · Paste Job Description <span class="req-tag">Optional · Needed for Job Match Score</span></div>', unsafe_allow_html=True)
    jd_input = st.text_area(
      "Paste Job Description",
      value=st.session_state.jd_input_val,
      height=188,
      placeholder="Paste the job requirements, preferred tools, and responsibilities here to compute your Job Match Score and Missing Skills...",
    )

# Sync editable text state
st.session_state.github_input_val = github_input
st.session_state.manual_skills_val = manual_skills
st.session_state.target_role_val = target_role
st.session_state.jd_input_val = jd_input

# Action Buttons
act_c1, act_c2 = st.columns([3.2, 1.0], gap="small")
with act_c1:
  run_btn = st.button("Analyze My Skills", use_container_width=True, type="primary")
with act_c2:
  st.button("Clear Inputs", use_container_width=True, type="secondary", on_click=_clear_inputs)

st.markdown("""
<div class="privacy-box">
  <b>Privacy &amp; Data Handling:</b> Uploaded PDF/DOCX resumes are temporarily processed solely to extract text and immediately deleted after extraction.
  Inputs and results stay only inside your active session and are not saved to any database. Public GitHub data is requested only when you enter a GitHub username.
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Execute Analysis Pipeline (Unchanged Backend Logic & Exact Scoring)
# ---------------------------------------------------------------------------

if run_btn:
  has_uploaded_resumes = resume_mode == "Upload Self-Made Resume" and bool(uploaded_files)
  has_built_resume = resume_mode == "Create Resume Here" and bool(built_resume_text.strip())
  has_resumes = has_uploaded_resumes or has_built_resume
  has_role_skills = bool(target_role.strip() or manual_skills.strip())
  has_jd = bool(jd_input.strip())
  has_github = bool(github_input.strip())

  if not has_resumes and not has_role_skills and not has_jd and not has_github:
    st.warning("Please upload or create a resume, enter a GitHub profile, job role/skills, or a job description — or pick a sample under **Try a Demo** in the sidebar.")
    st.stop()

  progress_bar = st.progress(5, text="Starting skill analysis...")
  try:
    all_resume_skills = []
    resume_text_first = ""
    empty_files = []

    if has_uploaded_resumes:
      progress_bar.progress(20, text="Reading uploaded resume files...")
      for i, file in enumerate(uploaded_files):
        progress_bar.progress(
          20 + int(20 * (i / max(1, len(uploaded_files)))),
          text=f"Extracting text from {file.name}...",
        )
        file_ext = file.name.rsplit(".", 1)[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
          tmp.write(file.getvalue())
          tmp_path = tmp.name

        try:
          text = extract_text(tmp_path)
        finally:
          if os.path.exists(tmp_path):
            os.remove(tmp_path)

        if not text or not text.strip():
          empty_files.append(file.name)
        elif not resume_text_first:
          resume_text_first = text

        if text:
          all_resume_skills.extend(extract_skills(text))

      all_resume_skills = list(set(all_resume_skills))
    elif has_built_resume:
      progress_bar.progress(25, text="Reading your custom-built resume...")
      resume_text_first = built_resume_text
      all_resume_skills = list(set(extract_skills(built_resume_text)))

    if empty_files:
      st.warning(
        f"No selectable text was found in: {', '.join(empty_files)}. "
        "If the file is a scanned image PDF, please upload a text-based PDF/DOCX or enter your skills manually."
      )

    if has_github:
      progress_bar.progress(45, text="Analyzing your GitHub repositories and languages...")
    else:
      progress_bar.progress(45, text="Preparing skill profile for semantic matching...")

    mossga_report = run_mossga_pipeline(
      resume_text=resume_text_first,
      github_input=github_input.strip() if has_github else "",
      jd_text=jd_input.strip() if has_jd else "",
      target_role=target_role.strip() or "General",
    )

    progress_bar.progress(72, text="Matching skills semantically and checking Skill Connections...")

    parsed_skills = [s.strip() for s in manual_skills.split(",") if s.strip()] if manual_skills else []
    if mossga_report and mossga_report.get("github_analysis"):
      gh_skills = mossga_report["github_analysis"].get("skills", [])
      parsed_skills = list(set(parsed_skills + gh_skills))
    if all_resume_skills:
      parsed_skills = list(set(parsed_skills + all_resume_skills))

    # Recompute cross-modal fusion if user customized Resume/GitHub importance in Advanced Settings
    if abs(resume_weight - 0.60) > 1e-6 and (all_resume_skills or (mossga_report.get("github_analysis") or {}).get("skills")):
      gh_only_skills = (mossga_report.get("github_analysis") or {}).get("skills", [])
      custom_fusion = fuse_skill_profiles(
        all_resume_skills,
        gh_only_skills,
        resume_weight=resume_weight,
        github_weight=github_weight,
      )
      mossga_report["fusion_result"] = custom_fusion
      mossga_report["fusion_summary"] = generate_fusion_summary(custom_fusion)

    # Support manual-skills + JD scoring when no resume/GitHub produced semantic_match,
    # or apply custom Skill Matching Strictness when modified from default (0.65).
    jd_skills_extracted = extract_skills(jd_input.strip()) if has_jd else []
    need_custom_threshold = abs(semantic_threshold - 0.65) > 1e-6
    need_manual_jd_match = has_jd and jd_skills_extracted and parsed_skills and not mossga_report.get("semantic_match")

    if (need_custom_threshold or need_manual_jd_match) and has_jd and jd_skills_extracted:
      base_skills = list({s.lower() for s in (mossga_report.get("fusion_result", {}).get("fused_skills") or [])} | {s.lower() for s in parsed_skills})
      if base_skills:
        eff_threshold = semantic_threshold if need_custom_threshold else 0.55
        match_res = semantic_skill_match(base_skills, jd_skills_extracted, threshold=eff_threshold)
        gap_res = calculate_semantic_gap_score(match_res)
        hyb_res = hybrid_scorer.compute_hybrid_score(set(base_skills), set(jd_skills_extracted), match_res)
        role_lbl = target_role.strip() or "Target Role"
        mossga_report["semantic_match"] = match_res
        mossga_report["gap_analysis"] = gap_res
        mossga_report["hybrid_scoring"] = hyb_res
        mossga_report["mossga_score"] = hyb_res["hybrid_score"]
        mossga_report["explainable_insights"] = explainability_engine.generate_explanations(
          gap_res.get("missing_with_severity", []), set(base_skills), role_lbl
        )
        mossga_report["career_path"] = {
          "next_skills": workforce_engine.predict_career_path(set(base_skills), role_lbl),
          "progression_model": workforce_engine.model_skill_progression(list(set(jd_skills_extracted))),
        }
        mossga_report["recommendations"] = generate_mossga_recommendations(
          gap_res, mossga_report["fusion_result"], target_role=role_lbl
        )

    progress_bar.progress(88, text="Building learning roadmap and summary report...")

    level = estimate_level(parsed_skills)
    missing_skills, roadmap = generate_skill_gap_and_roadmap(parsed_skills, target_role.strip() or "General")
    job_recs = generate_job_recommendations(parsed_skills, target_role.strip() or "General") if not has_jd else []

    tfidf_score = None
    sbert_score = None
    if has_resumes and has_jd and resume_text_first:
      cleaned = preprocess_text(clean_text(resume_text_first))
      jd_proc = preprocess_text(clean_text(jd_input))
      tfidf_score = float(calculate_similarity([cleaned], jd_proc)[0])
      sbert_score = float(calculate_sbert_similarity([cleaned], jd_proc)[0]) if use_sbert else 0.0

    if has_uploaded_resumes:
      mode_label = "Full Resume Analysis (Uploaded)"
      badge_class = "mode-full"
    elif has_built_resume:
      mode_label = f"Built Resume Analysis ({st.session_state.rb_style_val})"
      badge_class = "mode-full"
    elif has_github:
      mode_label = "GitHub Profile Analysis"
      badge_class = "mode-partial"
    else:
      mode_label = "Target Role & Skills Profile"
      badge_class = "mode-partial"

    st.session_state.analysis_payload = {
      "mode_label": mode_label,
      "badge_class": badge_class,
      "has_resumes": has_resumes,
      "has_jd": has_jd,
      "has_github": has_github,
      "target_role": target_role.strip() or "General",
      "parsed_skills": sorted(parsed_skills),
      "level": level,
      "missing_skills": missing_skills,
      "roadmap": roadmap,
      "job_recs": job_recs,
      "tfidf_score": tfidf_score,
      "sbert_score": sbert_score,
      "use_sbert": use_sbert,
      "semantic_threshold": semantic_threshold,
      "resume_weight": resume_weight,
      "github_weight": github_weight,
      "mossga_report": mossga_report,
    }

    progress_bar.progress(100, text="Analysis complete!")
    progress_bar.empty()
  except Exception as exc:
    progress_bar.empty()
    st.error(f"An error occurred while running the analysis: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# Render Analysis Results (Simplified Terminology + Accurate Methodology)
# ---------------------------------------------------------------------------

payload = st.session_state.analysis_payload

if not payload:
  p1, p2, p3 = st.columns(3, gap="medium")
  with p1:
    st.markdown("""
    <div class="kpi-card">
      <div class="kpi-label">1 · Skills Found in Resume</div>
      <div style="font-weight:700; color:#1a1523; margin:6px 0 4px 0;">Resume Section &amp; Skill Extraction</div>
      <div style="font-size:0.84rem; color:#4a4458;">Identifies skills, education, experience, and projects from PDF or DOCX resumes.</div>
    </div>
    """, unsafe_allow_html=True)
  with p2:
    st.markdown("""
    <div class="kpi-card">
      <div class="kpi-label">2 · Job Match Score</div>
      <div style="font-weight:700; color:#1a1523; margin:6px 0 4px 0;">Meaning-Based Skill Match</div>
      <div style="font-size:0.84rem; color:#4a4458;">Matches related skill names (like ML and Machine Learning) and highlights Missing Skills.</div>
    </div>
    """, unsafe_allow_html=True)
  with p3:
    st.markdown("""
    <div class="kpi-card">
      <div class="kpi-label">3 · What to Learn Next</div>
      <div style="font-weight:700; color:#1a1523; margin:6px 0 4px 0;">Prioritized Learning Plan</div>
      <div style="font-size:0.84rem; color:#4a4458;">Suggests prerequisite skills, courses, and a step-by-step learning roadmap.</div>
    </div>
    """, unsafe_allow_html=True)
  st.stop()


# ── Extract Persisted Results ─────────────────────────────────────────────
mossga_report = payload["mossga_report"] or {}
parsed_skills = payload["parsed_skills"]
level = payload["level"]
missing_skills = payload["missing_skills"]
roadmap = payload["roadmap"]
job_recs = payload["job_recs"]
has_resumes = payload["has_resumes"]
has_jd = payload["has_jd"]
target_role_disp = payload["target_role"]

hybrid = mossga_report.get("hybrid_scoring") or {}
sem_match = mossga_report.get("semantic_match") or {}
gap_data = mossga_report.get("gap_analysis") or {}
fusion_data = mossga_report.get("fusion_result") or {}
fusion_stats = fusion_data.get("fusion_stats") or {}
resume_analysis = mossga_report.get("resume_analysis") or {}

overall_match_score = float(mossga_report.get("mossga_score", 0) or 0)
job_match_score = float(sem_match.get("match_percentage", 0) or 0)
matched_list = sem_match.get("matched_skills", []) or []
exact_strengths = [m for m in matched_list if m.get("match_type") == "exact"]
partial_improve = [m for m in matched_list if m.get("match_type") != "exact"]
missing_detailed = gap_data.get("missing_with_severity", []) or []
validated_cnt = int(fusion_stats.get("validated_count", 0) or 0)

edu_list = resume_analysis.get("education") or []
exp_list = resume_analysis.get("experience") or []
proj_list = resume_analysis.get("projects") or []
has_edu = bool(edu_list and edu_list[0] != "No education details detected")
has_exp = bool(exp_list and exp_list[0] != "No experience details detected")
has_proj = bool(proj_list and proj_list[0] != "No project details detected")
has_sk = bool(parsed_skills)
sections_present = sum([has_edu, has_exp, has_proj, has_sk]) if has_resumes else (1 if has_sk else 0)
completeness_pct = int(round((sections_present / 4) * 100)) if has_resumes else (100 if has_sk else 0)

tier_text, tier_pill = score_tier_badge(overall_match_score if sem_match else completeness_pct)

# ── Report Bar + Improve Resume Popup + Downloadable Reports ─────────────
rh1, rh_fix, rh2, rh3 = st.columns([2.05, 1.25, 1.0, 0.9], gap="small")
with rh1:
  st.markdown(f"""
  <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:0.4rem 0;">
    <span class="mode-badge {payload['badge_class']}">{html.escape(payload['mode_label'].upper())}</span>
    <span style="font-size:0.9rem; color:#1a1523; font-weight:700;">Role: {html.escape(target_role_disp)}</span>
    <span style="font-size:0.84rem; color:#4a4458;">· Estimated Level: <b style="color:#5e3d70;">{html.escape(level)}</b></span>
  </div>
  """, unsafe_allow_html=True)

with rh_fix:
  if st.button("Improve & Create Resume", key="btn_open_resume_popup_bar", type="primary", use_container_width=True):
    _sync_builder_from_analysis(payload, force=False)
    open_resume_builder_dialog()

with rh2:
  pdf_lines = [
    "MoSSGA Pro - Skill Gap Analysis Report",
    f"Research System: {RESEARCH_PROJECT_TITLE}",
    "-" * 64,
    f"Desired Job Role: {target_role_disp}",
    f"Estimated Level: {level}",
    f"Overall Match Score (Hybrid): {overall_match_score:.1f} / 100",
    f"Job Match Score (Skill Match): {job_match_score:.1f}%",
    f"Skills Detected ({len(parsed_skills)}): {', '.join(parsed_skills) or 'None'}",
    f"Your Strengths ({len(exact_strengths)}): {', '.join(m['jd_skill'] for m in exact_strengths) or 'None'}",
    f"Skills to Improve ({len(partial_improve)}): {', '.join(m['jd_skill'] for m in partial_improve) or 'None'}",
    f"Missing Skills ({len(missing_skills)}): {', '.join(missing_skills) or 'None'}",
    "-" * 64,
    "Note: Match scores reflect text/repository alignment with the provided job",
    "description and are not a hiring probability. Undetected skills do not",
    "prove a candidate lacks those skills.",
  ]
  st.download_button(
    "Download PDF Report",
    data=build_pdf_report_bytes(pdf_lines),
    file_name=f"mossga_report_{target_role_disp.lower().replace(' ', '_')}.pdf",
    mime="application/pdf",
    use_container_width=True,
  )

with rh3:
  export_obj = {
    "research_project": RESEARCH_PROJECT_TITLE,
    "target_role": target_role_disp,
    "estimated_level": level,
    "overall_match_score": overall_match_score,
    "job_match_score": job_match_score,
    "detected_skills": parsed_skills,
    "missing_skills_role_benchmark": missing_skills,
    "hybrid_scoring": hybrid,
    "gap_analysis": gap_data,
  }
  st.download_button(
    "Download JSON",
    data=json.dumps(export_obj, indent=2),
    file_name=f"mossga_report_{target_role_disp.lower().replace(' ', '_')}.json",
    mime="application/json",
    use_container_width=True,
  )

st.markdown("""
<div class="disclaimer-box">
  <b>How to Read Your Results:</b> The <b>Overall Match Score</b> and <b>Job Match Score</b> reflect how well your uploaded resume and GitHub text match the job text — they are <b>not</b> a hiring probability. Skills not listed here may simply be phrased differently or omitted from your text, and do not prove you lack them.
</div>
""", unsafe_allow_html=True)

# ── Top 4 KPI Cards ───────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4, gap="medium")

with k1:
  display_score = f"{overall_match_score:.1f}" if sem_match else f"{completeness_pct}"
  score_title = "Overall Match Score" if sem_match else "Profile Readiness"
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">{score_title}</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{display_score}</span><span class="kpi-unit">/100</span></div>
      <span class="kpi-pill {tier_pill}">{tier_text}</span>
    </div>
    <div class="kpi-foot">{"Combines Skill Match, Skill Connections & ML" if sem_match else "Paste a Job Description to calculate"}</div>
  </div>
  """, unsafe_allow_html=True)

with k2:
  jd_total = len(matched_list) + len(missing_detailed)
  match_pill = "pill-green" if job_match_score >= 70 else ("pill-amber" if job_match_score >= 45 else "pill-red")
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">Job Match Score</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{job_match_score:.0f}%</span></div>
      <span class="kpi-pill {match_pill}">{len(matched_list)}/{jd_total if jd_total else 0} skills</span>
    </div>
    <div class="kpi-foot">{"Skill Match rate against job requirements" if sem_match else "Requires a pasted Job Description"}</div>
  </div>
  """, unsafe_allow_html=True)

with k3:
  sec_pill = "pill-green" if sections_present >= 3 else ("pill-amber" if sections_present >= 2 else "pill-plum")
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">Skills Found in Resume</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{resume_analysis.get('skill_count', 0) if has_resumes else 0}</span></div>
      <span class="kpi-pill {sec_pill}">{sections_present}/4 sections</span>
    </div>
    <div class="kpi-foot">{"Education, Experience, Projects & Skills" if has_resumes else "Upload a resume to scan sections"}</div>
  </div>
  """, unsafe_allow_html=True)

with k4:
  gh_cnt = fusion_stats.get("github_skill_count", 0)
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">Skills Found in GitHub</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{gh_cnt}</span></div>
      <span class="kpi-pill pill-plum">{validated_cnt} verified in both</span>
    </div>
    <div class="kpi-foot">{len(parsed_skills)} total skills across inputs</div>
  </div>
  """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Visualization Tabs (Simplified Terminology)
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
  "Summary & Resume",
  "Job Match & Missing Skills",
  "Skills Found in GitHub",
  "Resume vs GitHub",
  "What to Learn Next",
])

# --- TAB 1: Summary & Resume ---
with tab1:
  ov_left, ov_right = st.columns([1.15, 1.0], gap="large")

  with ov_left:
    with st.container(border=True):
      st.markdown("""
      <div class="panel-header">
        <div>
          <div class="panel-title">How Your Score Was Calculated</div>
          <div class="panel-sub">Skill Match, Skill Connections &amp; gap severity balance</div>
        </div>
        <span class="kpi-pill pill-plum">Hybrid Formula</span>
      </div>
      """, unsafe_allow_html=True)

      g_col, b_col = st.columns([0.9, 1.25], gap="medium")
      with g_col:
        gauge_score = overall_match_score if sem_match else float(completeness_pct)
        st.plotly_chart(build_score_donut(gauge_score), use_container_width=True, config={"displayModeBar": False})
      with b_col:
        if sem_match:
          bars_html = (
            health_bar_html("Skill Match (40% weight)", float(hybrid.get("semantic_score", job_match_score) or 0), "#735384")
            + health_bar_html("Skill Connections (30% weight)", float(hybrid.get("graph_score", 0) or 0), "#2563eb")
            + health_bar_html("ML Gap Component (30% weight)", float(hybrid.get("ml_score", 0) or 0), "#059669")
          )
        else:
          bars_html = (
            health_bar_html("Resume Section Coverage", float(completeness_pct), "#735384")
            + health_bar_html("Skill Breadth Signal", min(100.0, len(parsed_skills) * 8.0), "#2563eb")
          )
        st.markdown(f'<div style="padding-top:8px;">{bars_html}</div>', unsafe_allow_html=True)

  with ov_right:
    with st.container(border=True):
      st.markdown("""
      <div class="panel-header">
        <div>
          <div class="panel-title">Resume Section Checklist</div>
          <div class="panel-sub">Key sections extracted from your uploaded document</div>
        </div>
      </div>
      """, unsafe_allow_html=True)

      checklist_items = [
        ("Education", has_edu if has_resumes else False, "Found" if has_edu else ("Not detected" if has_resumes else "Upload resume")),
        ("Experience", has_exp if has_resumes else False, f"{len(resume_analysis.get('experience', []))} lines" if has_exp else ("Not detected" if has_resumes else "Upload resume")),
        ("Projects", has_proj if has_resumes else False, f"{len(resume_analysis.get('projects', []))} lines" if has_proj else ("Not detected" if has_resumes else "Upload resume")),
        ("Technical & Soft Skills", has_sk, f"{len(parsed_skills)} skills" if has_sk else "None found"),
      ]
      chk_html = ""
      for lbl, ok, status_txt in checklist_items:
        pill_cls = "pill-green" if ok else "pill-amber"
        chk_html += f'<div class="check-row"><span style="font-weight:600;">{lbl}</span><span class="kpi-pill {pill_cls}">{html.escape(status_txt)}</span></div>'
      st.markdown(chk_html, unsafe_allow_html=True)

      if missing_skills:
        top_missing = "".join(f'<span class="skill-badge-red">{html.escape(s)}</span>' for s in missing_skills[:6])
        st.markdown(f'<div style="margin-top:8px;"><span style="font-size:0.78rem; font-weight:700; color:#991b1b;">MISSING ROLE SKILLS:</span><br>{top_missing}</div>', unsafe_allow_html=True)

      st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
      if st.button("Create or Improve Your Resume Here", key="btn_open_resume_popup_chk", use_container_width=True, type="secondary"):
        _sync_builder_from_analysis(payload, force=False)
        open_resume_builder_dialog()

  if has_resumes and resume_analysis:
    st.markdown("### Extracted Resume Sections")
    sec1, sec2, sec3 = st.columns(3, gap="medium")
    with sec1:
      with st.container(border=True):
        st.markdown("**Education**")
        for e in (resume_analysis.get("education") or ["No education lines detected"]):
          st.markdown(f"<div style='color:#4a4458; font-size:0.86rem; padding:2px 0;'>• {html.escape(str(e))}</div>", unsafe_allow_html=True)
    with sec2:
      with st.container(border=True):
        st.markdown("**Experience**")
        for e in (resume_analysis.get("experience") or ["No experience lines detected"])[:5]:
          st.markdown(f"<div style='color:#4a4458; font-size:0.86rem; padding:2px 0;'>• {html.escape(str(e))}</div>", unsafe_allow_html=True)
    with sec3:
      with st.container(border=True):
        st.markdown("**Projects**")
        for p in (resume_analysis.get("projects") or ["No project lines detected"])[:5]:
          st.markdown(f"<div style='color:#4a4458; font-size:0.86rem; padding:2px 0;'>• {html.escape(str(p))}</div>", unsafe_allow_html=True)

  st.markdown("### All Detected Skills")
  if parsed_skills:
    badges = "".join(f'<span class="skill-badge">{html.escape(s)}</span>' for s in parsed_skills)
    st.markdown(f'<div class="glass-card" style="padding:15px;">{badges}</div>', unsafe_allow_html=True)
  else:
    st.info("No skills detected yet. Upload a text-based resume, enter your GitHub username, or type skills manually.")

  if payload["tfidf_score"] is not None:
    st.markdown("### Full-Text Comparison (Resume vs Job Description)")
    sc1, sc2 = st.columns(2)
    sc1.metric("Keyword Overlap (TF-IDF)", f"{payload['tfidf_score']:.4f}")
    sc2.metric("Meaning-Based Skill Match (SBERT)", f"{payload['sbert_score']:.4f}")


# --- TAB 2: Job Match & Missing Skills ---
with tab2:
  if sem_match:
    gap_score = float(gap_data.get("gap_score", 0) or 0)
    gap_severity = gap_data.get("gap_severity", "N/A")
    sev_col = "col-green" if gap_severity == "Low" else ("col-yellow" if gap_severity == "Medium" else "col-red")

    sm1, sm2, sm3, sm4 = st.columns(4, gap="medium")
    with sm1:
      st.markdown(f'<div class="score-card"><span class="score-val {score_color(job_match_score)}">{job_match_score:.1f}%</span><span class="score-lbl">Job Match Score</span></div>', unsafe_allow_html=True)
    with sm2:
      st.markdown(f'<div class="score-card"><span class="score-val {score_color(100 - gap_score)}">{gap_score:.1f}%</span><span class="score-lbl">Missing Skills Ratio</span></div>', unsafe_allow_html=True)
    with sm3:
      st.markdown(f'<div class="score-card"><span class="score-val {sev_col}">{html.escape(str(gap_severity))}</span><span class="score-lbl">Gap Level</span></div>', unsafe_allow_html=True)
    with sm4:
      st.markdown(f'<div class="score-card"><span class="score-val {score_color(overall_match_score)}">{overall_match_score:.1f}</span><span class="score-lbl">Overall Match Score</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    mg_left, mg_right = st.columns(2, gap="large")

    with mg_left:
      st.markdown("### Your Strengths & Skills to Improve")
      if exact_strengths:
        st.caption("Your Strengths (direct matches with the job description):")
        for m in exact_strengths:
          st.markdown(f"""
          <div class="match-row">
            <div>
              <b style="color:#1a1523;">{html.escape(m['jd_skill'].title())}</b>
              <span class="kpi-pill pill-green" style="margin-left:8px;">Your Strength</span>
            </div>
            <span class="kpi-pill pill-green">100%</span>
          </div>""", unsafe_allow_html=True)

      if partial_improve:
        st.caption("Skills to Improve (related skills matched semantically, <100%):")
        for m in partial_improve:
          sim = float(m.get("similarity", 0))
          st.markdown(f"""
          <div class="match-row">
            <div>
              <b style="color:#1a1523;">{html.escape(m['jd_skill'].title())}</b>
              <span style="color:#5b5568; margin:0 5px;">&larr;</span>
              <span style="color:#5e3d70; font-weight:600;">{html.escape(m['candidate_skill'].title())}</span>
              <span class="kpi-pill pill-amber" style="margin-left:6px;">Skill to Improve</span>
            </div>
            <span class="kpi-pill pill-amber">{sim:.0%}</span>
          </div>""", unsafe_allow_html=True)

      if not matched_list:
        st.info("No matching skills found for this job description.")

    with mg_right:
      st.markdown("### Missing Skills & How Your Score Was Calculated")
      explainable_insights = mossga_report.get("explainable_insights") or []
      if explainable_insights:
        for item in explainable_insights:
          skill_name = item.get("skill", "")
          insight = item.get("insight", "")
          prereqs = item.get("missing_prerequisites", [])

          sev = "Medium"
          importance = 0.5
          for m in missing_detailed:
            if m["skill"] == skill_name:
              sev = m["severity"]
              importance = m["importance"]
              break

          sev_border = "#dc2626" if sev == "Critical" else ("#d97706" if sev == "Important" else "#735384")
          sev_pill = "pill-red" if sev == "Critical" else ("pill-amber" if sev == "Important" else "pill-plum")
          prereq_html = (
            f"<div style='margin-top:8px; font-size:0.82rem; color:#991b1b; background:#fef2f2; padding:6px 10px; border-radius:8px;'>"
            f"<b>Skill Connections — Foundational Skills First:</b> {html.escape(', '.join(p.title() for p in prereqs))}</div>"
            if prereqs else ""
          )
          st.markdown(f"""
          <div class="glass-card" style="padding:14px 16px; border-left:4px solid {sev_border};">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
              <b style="color:#1a1523; font-size:1rem;">{html.escape(skill_name.title())}</b>
              <span class="kpi-pill {sev_pill}">{html.escape(sev)} · Priority {importance}</span>
            </div>
            <p style="color:#4a4458; font-size:0.88rem; margin:7px 0 0 0;">{html.escape(insight)}</p>
            {prereq_html}
          </div>""", unsafe_allow_html=True)
      elif missing_detailed:
        for item in missing_detailed:
          sev = item["severity"]
          sev_pill = "pill-red" if sev == "Critical" else ("pill-amber" if sev == "Important" else "pill-plum")
          st.markdown(f"""
          <div class="match-row">
            <b style="color:#1a1523;">{html.escape(item['skill'].title())}</b>
            <span class="kpi-pill {sev_pill}">{html.escape(sev)} · Priority {item['importance']}</span>
          </div>""", unsafe_allow_html=True)
      else:
        st.success("All extracted skills from this job description matched your profile.")

    sim_matrix = sem_match.get("similarity_matrix", [])
    jd_resolved = sem_match.get("jd_resolved", [])
    cand_resolved = sem_match.get("candidate_resolved", [])
    if sim_matrix and len(sim_matrix) <= 20 and len(sim_matrix[0]) <= 20:
      st.markdown("### Skill Match Heatmap")
      fig_heat = go.Figure(data=go.Heatmap(
        z=sim_matrix,
        x=[s.title() for s in cand_resolved[:20]],
        y=[s.title() for s in jd_resolved[:20]],
        colorscale=[[0, "#f6f4fb"], [0.45, "#dfd3ee"], [0.75, "#9b7fa8"], [1, "#735384"]],
        text=[[f"{v:.2f}" for v in row] for row in sim_matrix],
        texttemplate="%{text}",
        textfont=dict(size=10, color="#1a1523"),
      ))
      plotly_light_layout(fig_heat, height=440, title="Job Skills vs Your Skills — Skill Match Matrix")
      fig_heat.update_layout(xaxis_title="Your Skills", yaxis_title="Job Requirements")
      st.plotly_chart(fig_heat, use_container_width=True)

  else:
    st.info("Paste a Job Description and upload a Resume or link your GitHub profile to view your Job Match Score and Missing Skills.")


# --- TAB 3: Skills Found in GitHub ---
with tab3:
  gh = mossga_report.get("github_analysis")
  if gh:
    if gh.get("status") == "success":
      profile = gh.get("profile", {})
      st.markdown(f"""
      <div class="glass-card">
        <div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">
          <img src="{html.escape(profile.get('avatar_url', ''))}" style="width:60px; height:60px; border-radius:50%; border:2px solid #d7c7ea;" />
          <div>
            <div style="font-size:1.15rem; font-weight:800; color:#1a1523;">{html.escape(profile.get('name') or profile.get('username', ''))}</div>
            <div style="color:#4a4458; font-size:0.86rem;">@{html.escape(profile.get('username', ''))} · {profile.get('public_repos', 0)} public repos · {profile.get('followers', 0)} followers</div>
            <div style="color:#6b6578; font-size:0.83rem; margin-top:2px;">{html.escape(profile.get('bio') or 'No bio')}</div>
          </div>
        </div>
      </div>
      """, unsafe_allow_html=True)

      metrics = gh.get("contribution_metrics", {})
      gm1, gm2, gm3, gm4 = st.columns(4)
      gm1.metric("Repos Analyzed", gh.get("repos_analyzed", 0))
      gm2.metric("Total Stars", metrics.get("total_stars", 0))
      gm3.metric("Languages", metrics.get("language_diversity", 0))
      gm4.metric("Avg Project Complexity", f"{metrics.get('avg_project_complexity', 0)}%")

      languages = gh.get("languages", {})
      if languages:
        lang_df = pd.DataFrame([
          {"Language": lang, "Percentage": pct}
          for lang, pct in list(languages.items())[:10]
        ])
        fig_lang = px.bar(
          lang_df,
          x="Language",
          y="Percentage",
          color="Percentage",
          color_continuous_scale=[[0, "#d7c7ea"], [0.5, "#9b7fa8"], [1, "#735384"]],
        )
        fig_lang.update_traces(marker_line_width=0)
        plotly_light_layout(fig_lang, height=330, title="Top Languages in Public Repositories")
        st.plotly_chart(fig_lang, use_container_width=True)

      gh_skills = gh.get("skills", [])
      if gh_skills:
        st.markdown("### Skills Found in GitHub")
        skill_sources = gh.get("skill_sources", {})
        src_cols = st.columns(3, gap="medium")
        with src_cols[0]:
          with st.container(border=True):
            st.markdown("**From Languages**")
            badges = "".join(f'<span class="skill-badge">{html.escape(s)}</span>' for s in skill_sources.get("from_languages", []))
            st.markdown(badges or "*None*", unsafe_allow_html=True)
        with src_cols[1]:
          with st.container(border=True):
            st.markdown("**From Repository Topics**")
            badges = "".join(f'<span class="skill-badge-blue">{html.escape(s)}</span>' for s in skill_sources.get("from_topics", []))
            st.markdown(badges or "*None*", unsafe_allow_html=True)
        with src_cols[2]:
          with st.container(border=True):
            st.markdown("**From Descriptions**")
            badges = "".join(f'<span class="skill-badge-green">{html.escape(s)}</span>' for s in skill_sources.get("from_descriptions", []))
            st.markdown(badges or "*None*", unsafe_allow_html=True)

      projects = gh.get("projects", [])
      if projects:
        st.markdown("### Top Repositories by Complexity")
        for proj in projects[:6]:
          complexity = float(proj.get("complexity_score", 0) or 0)
          bar_color = "#059669" if complexity >= 50 else ("#d97706" if complexity >= 25 else "#735384")
          st.markdown(f"""
          <div class="glass-card" style="padding:14px 18px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
              <div>
                <b style="color:#1a1523; font-size:0.96rem;">{html.escape(proj['name'])}</b>
                <span style="color:#5b5568; margin-left:10px; font-size:0.82rem;">Stars: {proj.get('stargazers_count', 0)} · Forks: {proj.get('forks_count', 0)}</span>
              </div>
              <span style="color:{bar_color}; font-weight:700; font-size:0.88rem;">{complexity:.0f}%</span>
            </div>
            <div class="health-bar-track" style="height:6px; margin-bottom:7px;">
              <div class="health-bar-fill" style="background:{bar_color}; width:{min(100, complexity)}%;"></div>
            </div>
            <span style="color:#4a4458; font-size:0.84rem;">{html.escape((proj.get('description') or 'No description')[:140])}</span>
          </div>""", unsafe_allow_html=True)

    elif gh.get("status") == "no_repos":
      st.warning("GitHub profile found, but no public repositories were available to analyze.")
    else:
      st.error("Could not fetch GitHub profile. Please check the username/URL or wait for GitHub API rate limits.")
  else:
    st.info("Enter your GitHub username or profile link to see Skills Found in GitHub.")


# --- TAB 4: Resume vs GitHub (Cross-Modal Comparison) ---
with tab4:
  if fusion_data and fusion_data.get("fused_skills"):
    val = fusion_data.get("validation_summary", {})
    fm1, fm2, fm3, fm4 = st.columns(4)
    fm1.metric("Unique Skills", fusion_stats.get("total_unique", 0))
    fm2.metric("Confirmed in Both", fusion_stats.get("validated_count", 0))
    fm3.metric("Cross-Check Rate", f"{fusion_stats.get('validation_rate', 0)}%")
    fm4.metric("Resume vs GitHub", f"{fusion_stats.get('resume_skill_count', 0)} / {fusion_stats.get('github_skill_count', 0)}")

    if mossga_report.get("fusion_summary"):
      st.info(mossga_report["fusion_summary"])

    comp1, comp2, comp3 = st.columns(3, gap="medium")
    with comp1:
      with st.container(border=True):
        st.markdown("#### Confirmed in Both")
        items = val.get("both_sources", [])
        if items:
          for s in items:
            conf = fusion_data.get("confidence_scores", {}).get(s, 0)
            st.markdown(f'<div class="source-item source-both"><span>{html.escape(s.title())}</span><span>{conf}</span></div>', unsafe_allow_html=True)
        else:
          st.caption("No overlapping skills found yet.")

    with comp2:
      with st.container(border=True):
        st.markdown("#### Skills Found in Resume Only")
        items = val.get("resume_only", [])
        if items:
          for s in items:
            conf = fusion_data.get("confidence_scores", {}).get(s, 0)
            st.markdown(f'<div class="source-item source-resume"><span>{html.escape(s.title())}</span><span>{conf}</span></div>', unsafe_allow_html=True)
        else:
          st.caption("No resume-only skills.")

    with comp3:
      with st.container(border=True):
        st.markdown("#### Skills Found in GitHub Only")
        items = val.get("github_only", [])
        if items:
          for s in items:
            conf = fusion_data.get("confidence_scores", {}).get(s, 0)
            st.markdown(f'<div class="source-item source-github"><span>{html.escape(s.title())}</span><span>{conf}</span></div>', unsafe_allow_html=True)
        else:
          st.caption("No GitHub-only skills.")

    conf_scores = fusion_data.get("confidence_scores", {})
    if conf_scores:
      conf_df = pd.DataFrame([
        {
          "Skill": s.title(),
          "Confidence": c,
          "Source": "Both" if s in val.get("both_sources", []) else ("Resume" if s in val.get("resume_only", []) else "GitHub"),
        }
        for s, c in sorted(conf_scores.items(), key=lambda x: -x[1])[:15]
      ])
      fig_conf = px.bar(
        conf_df,
        x="Skill",
        y="Confidence",
        color="Source",
        color_discrete_map={"Both": "#059669", "Resume": "#735384", "GitHub": "#d97706"},
      )
      fig_conf.update_traces(marker_line_width=0)
      plotly_light_layout(fig_conf, height=340, title="Skill Confidence Across Resume & GitHub")
      st.plotly_chart(fig_conf, use_container_width=True)
  else:
    st.info("Upload a resume and/or enter your GitHub username to compare Skills Found in Resume vs Skills Found in GitHub.")


# --- TAB 5: What to Learn Next (Recommendations & Roadmap) ---
with tab5:
  recs = mossga_report.get("recommendations") or {}
  skill_recs = recs.get("skill_recommendations", [])
  career_path_data = mossga_report.get("career_path") or {}

  if skill_recs:
    st.markdown("### What to Learn Next (Courses & Priorities)")
    for rec in skill_recs:
      imp = rec.get("importance", "Medium")
      imp_pill = "pill-red" if imp == "Critical" else ("pill-amber" if imp == "Important" else "pill-plum")
      courses_links = " · ".join(
        f'<a href="{html.escape(c.get("url", "#"))}" target="_blank" style="color:#5e3d70; font-weight:600; text-decoration:none;">{html.escape(c["title"])}</a> <span style="color:#6b6578;">({html.escape(c["platform"])})</span>'
        for c in rec.get("courses", [])
      )
      st.markdown(f"""
      <div class="glass-card" style="padding:14px 18px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
          <b style="color:#1a1523; font-size:1rem;">{html.escape(rec['skill'].title())}</b>
          <span class="kpi-pill {imp_pill}">{html.escape(imp)}</span>
        </div>
        <p style="color:#4a4458; font-size:0.88rem; margin:6px 0;">{html.escape(rec['action'])}</p>
        <div style="font-size:0.84rem;">Resources: {courses_links}</div>
      </div>""", unsafe_allow_html=True)

  if career_path_data.get("next_skills"):
    st.markdown("### Related Next Skills (Based on Skill Connections)")
    ns_html = "".join(f'<span class="skill-badge-green">{html.escape(s.title())}</span>' for s in career_path_data["next_skills"])
    st.markdown(f'<div class="glass-card" style="padding:14px;">{ns_html}</div>', unsafe_allow_html=True)

  if recs.get("career_steps") or recs.get("improvement_areas"):
    st.markdown("### Actionable Career Steps")
    with st.container(border=True):
      for step in recs.get("career_steps", []):
        st.markdown(step)
      for area in recs.get("improvement_areas", []):
        st.markdown(area)

  if roadmap:
    st.markdown("### Personalized Learning Roadmap")
    for step in roadmap:
      level_key = "beginner" if "Beginner" in step["level"] else ("intermediate" if "Intermediate" in step["level"] else "advanced")
      color_map = {"beginner": "#059669", "intermediate": "#735384", "advanced": "#2563eb"}
      c = color_map[level_key]
      st.markdown(f"""
      <div class="roadmap-card roadmap-{level_key}">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:6px;">
          <b style="color:{c};">{html.escape(step['level'])}</b>
          <span class="kpi-pill pill-plum">{html.escape(step['timeline'])}</span>
        </div>
        <div style="color:#1a1523; font-size:0.92rem; font-weight:600; margin-bottom:4px;">{html.escape(step['focus'])}</div>
        <div style="color:#4a4458; font-size:0.83rem;">Skills: {html.escape(', '.join(step['technologies']))}</div>
        <div style="color:#5b5568; font-size:0.81rem; margin-top:4px;">Resources: {html.escape(step['resources'])}</div>
      </div>""", unsafe_allow_html=True)

  if job_recs:
    st.markdown("### Suggested Job Roles Based on Your Skills")
    for job in job_recs:
      m_pct = job.get("match_percent", "—")
      st.markdown(f"""
      <div class="glass-card" style="padding:14px 18px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:4px;">
          <b style="color:#1a1523; font-size:1rem;">{html.escape(job['role'])}</b>
          <span class="kpi-pill pill-green">{m_pct}% match</span>
        </div>
        <span style="color:#4a4458; font-size:0.88rem;">{html.escape(job['reason'])}</span>
      </div>""", unsafe_allow_html=True)

  if parsed_skills:
    st.markdown("### Career Guidance")
    st.info(generate_career_guidance(level, target_role_disp))

  if not skill_recs and not roadmap and not job_recs:
    st.info("Add a resume and job description, or specify a desired role, to generate learning recommendations.")
