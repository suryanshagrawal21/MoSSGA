from __future__ import annotations
import html
import json
import os
import tempfile
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.matcher import calculate_similarity, calculate_sbert_similarity
from src.parser import extract_text
from src.preprocessing import clean_text, extract_skills, preprocess_text
from src.mossga_engine import run_mossga_pipeline
from src.career_intelligence import (
  ROLE_SKILL_DB,
  estimate_level,
  generate_skill_gap_and_roadmap,
  generate_job_recommendations,
  generate_career_guidance,
)
from src.knowledge_graph import SKILL_TAXONOMY, SkillKnowledgeGraph

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------

st.set_page_config(
  page_title="MoSSGA — Resume & Skill Gap Analyzer",
  page_icon="🎯",
  layout="wide",
  initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Unified Matchire-Style Light Theme CSS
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

  /* Keep Streamlit header transparent & lightweight so sidebar toggle & cloud toolbar never clip content */
  header[data-testid="stHeader"] {
    background: rgba(246, 244, 251, 0.72) !important;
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
    padding-bottom: 3rem !important;
    max-width: 1460px !important;
  }
  @media (max-width: 768px) {
    .stMainBlockContainer,
    .block-container {
      padding-left: 1rem !important;
      padding-right: 1rem !important;
      padding-top: 3rem !important;
    }
  }

  /* ── Sidebar Navigation & Controls ──────────────────────── */
  section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e8e0f0 !important;
  }
  section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1.1rem !important;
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
    color: #6b6578 !important;
  }
  section[data-testid="stSidebar"] hr {
    border-color: #ebe6f3 !important;
    margin: 0.9rem 0 !important;
  }

  /* Sidebar active nav button (primary) vs inactive nav/preset (secondary) */
  section[data-testid="stSidebar"] button[kind="primary"],
  section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: #f1ecf7 !important;
    color: #6a4878 !important;
    border: 1px solid #d7c7ea !important;
    border-left: 3.5px solid #735384 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.86rem !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.55rem 0.85rem !important;
    box-shadow: 0 1px 4px rgba(115, 83, 132, 0.08) !important;
  }
  section[data-testid="stSidebar"] button[kind="primary"] p,
  section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {
    color: #6a4878 !important;
    font-weight: 700 !important;
  }

  section[data-testid="stSidebar"] button[kind="secondary"],
  section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: #ffffff !important;
    color: #4a4458 !important;
    border: 1px solid #ece7f4 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.5rem 0.85rem !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
  }
  section[data-testid="stSidebar"] button[kind="secondary"]:hover,
  section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
    background: #f8f5fc !important;
    border-color: #d7c7ea !important;
    color: #6a4878 !important;
  }
  section[data-testid="stSidebar"] button[kind="secondary"] p,
  section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p {
    color: #4a4458 !important;
  }

  /* ── Typography ─────────────────────────────────────────── */
  h1, h2, h3, h4, h5 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: -0.02em !important;
    color: #1a1523 !important;
  }
  .stMarkdown p, .stMarkdown li {
    color: #5b5568;
  }
  .stMarkdown strong, .stMarkdown b {
    color: #1a1523;
  }

  /* ── Top Workspace Bar ──────────────────────────────────── */
  .mossga-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 16px;
    padding: 12px 20px;
    margin-bottom: 1.15rem;
    box-shadow: 0 2px 10px rgba(115, 83, 132, 0.05);
  }
  .topbar-left {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand-logo-mark {
    width: 38px; height: 38px; border-radius: 11px;
    background: linear-gradient(135deg, #735384, #9b7fa8);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem;
    color: #ffffff;
    box-shadow: 0 4px 10px rgba(115, 83, 132, 0.22);
    flex-shrink: 0;
  }
  .topbar-crumb {
    font-size: 0.72rem;
    font-weight: 700;
    color: #8f889c;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  .topbar-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.05rem;
    font-weight: 800;
    color: #1a1523;
    letter-spacing: -0.02em;
  }
  .brand-badge {
    display: inline-block;
    background: #f1ecf7;
    color: #6a4878;
    border: 1px solid #d7c7ea;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    letter-spacing: 0.04em;
    vertical-align: middle;
    margin-left: 6px;
  }
  .nav-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .status-live {
    display: flex; align-items: center; gap: 6px;
    background: #f0fdf4; border: 1px solid #bbf7d0;
    border-radius: 999px; padding: 5px 12px;
    font-size: 0.74rem; font-weight: 600;
    color: #166534;
  }
  .pulse-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #22c55e;
    display: inline-block;
    animation: pulse 1.8s ease-in-out infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.8); }
  }
  .nav-gh-btn {
    display: inline-flex; align-items: center; gap: 7px;
    background: #1a1523; color: #ffffff !important;
    border-radius: 999px; padding: 6px 14px;
    font-size: 0.76rem; font-weight: 600;
    text-decoration: none;
    transition: background 0.18s ease;
  }
  .nav-gh-btn:hover { background: #332945; color: #ffffff !important; }

  /* ── Page Header Banner ─────────────────────────────────── */
  .page-header-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 1rem;
  }
  .page-h1 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.65rem;
    font-weight: 800;
    color: #1a1523;
    letter-spacing: -0.03em;
    margin: 0;
    line-height: 1.2;
  }
  .page-sub {
    font-size: 0.9rem;
    color: #6b6578;
    margin: 4px 0 0 0;
  }
  .status-bar {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 1.1rem;
  }
  .status-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 11px; border-radius: 999px;
    font-size: 0.74rem; font-weight: 600;
    background: #ffffff; border: 1px solid #e4dbf0;
    color: #5b5568;
  }
  .status-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #22c55e;
    display: inline-block;
  }

  /* ── White Cards & Panels ───────────────────────────────── */
  .glass-card {
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 1rem;
    box-shadow: 0 2px 10px rgba(115, 83, 132, 0.04);
    color: #1a1523;
  }
  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
  }
  .panel-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: #1a1523;
    margin: 0;
  }
  .panel-sub {
    font-size: 0.8rem;
    color: #6b6578;
  }

  /* Intake panel styling using Streamlit container borders */
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #e8e0f0 !important;
    border-radius: 16px !important;
    padding: 18px 20px !important;
    box-shadow: 0 2px 10px rgba(115, 83, 132, 0.04) !important;
  }

  /* ── Matchire-Style KPI Cards ───────────────────────────── */
  .kpi-card {
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 2px 10px rgba(115, 83, 132, 0.05);
    position: relative;
    height: 100%;
  }
  .kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }
  .kpi-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: #6b6578;
  }
  .kpi-icon {
    width: 28px; height: 28px;
    border-radius: 8px;
    background: #f5f1fa;
    color: #735384;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.9rem;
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
    font-size: 1.95rem;
    font-weight: 800;
    color: #1a1523;
    letter-spacing: -0.03em;
    line-height: 1.1;
  }
  .kpi-unit {
    font-size: 0.9rem;
    font-weight: 600;
    color: #8f889c;
    margin-left: 2px;
  }
  .kpi-pill {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
  }
  .pill-green  { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
  .pill-amber  { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
  .pill-red    { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
  .pill-plum   { background: #f3edf9; color: #6a4878; border: 1px solid #d7c7ea; }
  .pill-blue   { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
  .kpi-foot {
    margin-top: 8px;
    font-size: 0.78rem;
    color: #8f889c;
    font-weight: 500;
  }

  /* Legacy Score Cards (kept for compatibility & clarity) */
  .score-card {
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 16px;
    padding: 18px 16px;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow: 0 2px 10px rgba(115, 83, 132, 0.05);
  }
  .score-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #735384, #9b7fa8);
  }
  .score-val {
    display: block;
    font-size: 2.1rem;
    font-weight: 800;
    color: #1a1523;
    line-height: 1.15;
    font-family: 'Plus Jakarta Sans', sans-serif;
    letter-spacing: -0.03em;
  }
  .score-lbl {
    display: block;
    font-size: 0.73rem;
    color: #6b6578;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-top: 4px;
  }
  .col-green  { color: #059669 !important; }
  .col-yellow { color: #d97706 !important; }
  .col-red    { color: #dc2626 !important; }
  .col-blue   { color: #2563eb !important; }
  .col-purple { color: #735384 !important; }

  /* ── Progress Bars (Matchire Health Metrics) ────────────── */
  .health-bar-wrap { margin-bottom: 14px; }
  .health-bar-head {
    display: flex; justify-content: space-between;
    font-size: 0.83rem; font-weight: 600; color: #1a1523;
    margin-bottom: 5px;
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

  /* ── Checklist & Row Lists ──────────────────────────────── */
  .check-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 12px;
    border: 1px solid #f0eaf7;
    background: #fbfafd;
    border-radius: 10px;
    margin-bottom: 7px;
    font-size: 0.85rem;
  }
  .match-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 14px;
    background: #ffffff;
    border: 1px solid #e8e0f0;
    border-radius: 12px;
    margin-bottom: 7px;
    box-shadow: 0 1px 3px rgba(115, 83, 132, 0.03);
  }
  .source-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 12px;
    border-radius: 9px;
    margin: 5px 0;
    font-size: 0.85rem;
    font-weight: 600;
  }
  .source-both   { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
  .source-resume { background: #f3edf9; color: #5b3d6b; border: 1px solid #d7c7ea; }
  .source-github { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }

  /* ── Section Titles & Badges ────────────────────────────── */
  .sidebar-section-title {
    font-size: 0.7rem;
    font-weight: 700;
    color: #8f889c;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 1rem 0 0.45rem 0;
    padding-bottom: 5px;
    border-bottom: 1px solid #ede8f4;
  }
  .input-section-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #735384;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin: 0.25rem 0 0.45rem 0;
  }
  .hero-badge {
    display: inline-block;
    background: #f1ecf7;
    border: 1px solid #d7c7ea;
    color: #6a4878;
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 0.72rem;
    font-weight: 700;
  }

  /* ── Skill Badges ───────────────────────────────────────── */
  .skill-badge {
    display: inline-block;
    background: #f3edf9;
    color: #5b3d6b;
    border: 1px solid #d7c7ea;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 3px;
  }
  .skill-badge-red {
    display: inline-block;
    background: #fef2f2;
    color: #b91c1c;
    border: 1px solid #fecaca;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 3px;
  }
  .skill-badge-green {
    display: inline-block;
    background: #ecfdf5;
    color: #047857;
    border: 1px solid #a7f3d0;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 3px;
  }
  .skill-badge-blue {
    display: inline-block;
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 3px;
  }

  /* ── Mode Badges ────────────────────────────────────────── */
  .mode-badge {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
  }
  .mode-full     { background: #f3edf9; color: #6a4878; border: 1px solid #d7c7ea; }
  .mode-partial  { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
  .mode-guidance { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }

  /* ── Roadmap Cards ──────────────────────────────────────── */
  .roadmap-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 10px;
    border-left: 4px solid #735384;
    border-top: 1px solid #e8e0f0;
    border-right: 1px solid #e8e0f0;
    border-bottom: 1px solid #e8e0f0;
    color: #1a1523;
    box-shadow: 0 1px 5px rgba(115, 83, 132, 0.04);
  }
  .roadmap-beginner     { border-left-color: #059669; }
  .roadmap-intermediate { border-left-color: #735384; }
  .roadmap-advanced     { border-left-color: #2563eb; }

  /* ── Empty State ────────────────────────────────────────── */
  .empty-state {
    text-align: center;
    padding: 36px 24px;
    background: #ffffff;
    border: 1.5px dashed #d7c7ea;
    border-radius: 16px;
    margin: 0.8rem 0;
  }
  .empty-state-icon { font-size: 2.4rem; display: block; margin-bottom: 10px; }
  .empty-state-text {
    color: #6b6578;
    font-size: 0.92rem;
    font-weight: 500;
  }

  /* ── Streamlit Input Widgets & Main Buttons ─────────────── */
  .stTextInput > div > div > input,
  .stTextArea > div > div > textarea,
  .stSelectbox > div > div {
    background: #faf9fd !important;
    border: 1px solid #dcd1eb !important;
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
  .stTextArea > div > div > textarea::placeholder { color: #9490a0 !important; }
  .stTextInput label, .stTextArea label, .stSelectbox label,
  .stSlider label, .stFileUploader label, .stCheckbox label,
  .stCheckbox label p {
    color: #1a1523 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
  }

  /* File uploader */
  section[data-testid="stFileUploaderDropzone"] {
    background: #faf9fd !important;
    border: 1.5px dashed #cbbce0 !important;
    border-radius: 12px !important;
    padding: 0.9rem !important;
  }
  section[data-testid="stFileUploaderDropzone"] * {
    color: #4a4458 !important;
  }

  /* Main Area Buttons */
  .stMain button[kind="primary"],
  .stMain [data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #735384, #87639a) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.2rem !important;
    box-shadow: 0 3px 10px rgba(115, 83, 132, 0.25) !important;
    transition: all 0.16s ease !important;
  }
  .stMain button[kind="primary"]:hover,
  .stMain [data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #5f426e, #735384) !important;
    transform: translateY(-1px) !important;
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
    color: #4a4458 !important;
    border: 1px solid #d7c7ea !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
  }
  .stMain button[kind="secondary"]:hover,
  .stMain [data-testid="stBaseButton-secondary"]:hover,
  .stDownloadButton > button:hover {
    background: #f5f1fa !important;
    color: #6a4878 !important;
    border-color: #735384 !important;
  }
  .stDownloadButton > button p {
    color: #4a4458 !important;
  }

  /* ── Tabs ───────────────────────────────────────────────── */
  .stTabs [data-baseweb="tab-list"] {
    background: #ffffff !important;
    border: 1px solid #e8e0f0 !important;
    border-radius: 14px !important;
    padding: 5px !important;
    gap: 4px !important;
    box-shadow: 0 1px 4px rgba(115, 83, 132, 0.04) !important;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 10px !important;
    color: #6b6578 !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 8px 16px !important;
    border: none !important;
  }
  .stTabs [aria-selected="true"] {
    background: #f1ecf7 !important;
    color: #6a4878 !important;
    font-weight: 700 !important;
  }

  /* ── Metric Cards ───────────────────────────────────────── */
  div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #e8e0f0 !important;
    border-radius: 14px !important;
    padding: 15px 18px !important;
    box-shadow: 0 2px 8px rgba(115, 83, 132, 0.04) !important;
  }
  div[data-testid="stMetricValue"] {
    color: #1a1523 !important;
    font-weight: 800 !important;
    font-size: 1.65rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
  }
  div[data-testid="stMetricLabel"] {
    color: #6b6578 !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
  }

  /* ── Dataframes / Tables ────────────────────────────────── */
  .stDataFrame, .stTable {
    background: #ffffff !important;
    border: 1px solid #e8e0f0 !important;
    border-radius: 12px !important;
  }

  /* ── Progress & Scrollbar ───────────────────────────────── */
  .stProgress > div > div > div { background: linear-gradient(90deg, #735384, #9b7fa8) !important; }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: #f6f4fb; }
  ::-webkit-scrollbar-thumb { background: #d8cce8; border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: #b8a8d0; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Plotly Light Theme Helpers
# ---------------------------------------------------------------------------

def plotly_light_layout(fig, height=360, title=None):
  """Apply consistent Matchire-inspired light theme to all Plotly charts."""
  updates = dict(
    template="simple_white",
    height=height,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(246,244,251,0.35)",
    font=dict(family="Inter, sans-serif", color="#5b5568", size=12),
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
    tickfont=dict(color="#6b6578"),
  )
  fig.update_yaxes(
    gridcolor="rgba(115,83,132,0.08)",
    linecolor="rgba(115,83,132,0.16)",
    tickfont=dict(color="#6b6578"),
  )
  return fig


def build_score_donut(score_value: float) -> go.Figure:
  """Create a clean Matchire-style donut gauge for the overall resume score."""
  val = max(0.0, min(100.0, float(score_value or 0)))
  remainder = max(0.0, 100.0 - val)
  ring_color = "#735384" if val >= 65 else ("#d97706" if val >= 40 else "#dc2626")

  fig = go.Figure(data=[
    go.Pie(
      values=[val, remainder],
      labels=["Score", "Gap"],
      hole=0.72,
      sort=False,
      direction="clockwise",
      textinfo="none",
      hoverinfo="label+percent",
      marker=dict(colors=[ring_color, "#ece6f5"], line=dict(width=0)),
    )
  ])
  fig.update_layout(
    height=210,
    margin=dict(l=8, r=8, t=8, b=8),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    showlegend=False,
    annotations=[
      dict(
        text=f"<b>{val:.0f}</b><br><span style='font-size:11px;color:#6b6578;'>out of 100</span>",
        x=0.5,
        y=0.5,
        font=dict(size=24, color="#1a1523", family="Plus Jakarta Sans"),
        showarrow=False,
      )
    ],
  )
  return fig


# ---------------------------------------------------------------------------
# Helpers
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
    return "Strong Match", "pill-green"
  if v >= 50:
    return "Moderate Fit", "pill-amber"
  return "Needs Upskilling", "pill-red"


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
# Session State Initialization
# ---------------------------------------------------------------------------

DEFAULTS = {
  "active_nav": "Resume Analyzer",
  "target_role_val": "",
  "manual_skills_val": "",
  "jd_input_val": "",
  "github_input_val": "",
  "analysis_payload": None,
}
for k, v in DEFAULTS.items():
  if k not in st.session_state:
    st.session_state[k] = v


def load_demo_profile(role: str, skills: str, github_user: str, jd: str):
  st.session_state.target_role_val = role
  st.session_state.manual_skills_val = skills
  st.session_state.github_input_val = github_user
  st.session_state.jd_input_val = jd
  st.session_state.active_nav = "Resume Analyzer"
  st.session_state.analysis_payload = None


# ---------------------------------------------------------------------------
# Sidebar: Main Menu, Quick Samples & Engine Controls
# ---------------------------------------------------------------------------

NAV_ITEMS = [
  ("Resume Analyzer", "📊  Resume Analyzer"),
  ("Skill Graph", "🌐  Skill Graph & Roles"),
  ("Architecture", "🧠  Pipeline Architecture"),
  ("System Health", "⚡  System Diagnostics"),
]

with st.sidebar:
  st.markdown("""
  <div style="display:flex; align-items:center; gap:11px; padding:4px 2px 14px 2px; border-bottom:1px solid #ede8f4; margin-bottom:10px;">
    <div style="width:36px; height:36px; border-radius:10px; background:linear-gradient(135deg,#735384,#9b7fa8); display:flex; align-items:center; justify-content:center; font-size:1.1rem; color:#ffffff; flex-shrink:0;">🎯</div>
    <div>
      <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.1rem; font-weight:800; color:#1a1523; line-height:1.1;">MoSSGA</div>
      <div style="font-size:0.72rem; color:#6b6578; font-weight:500;">Resume &amp; Talent Intelligence</div>
    </div>
  </div>
  """, unsafe_allow_html=True)

  st.markdown('<div class="sidebar-section-title">Main Menu</div>', unsafe_allow_html=True)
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

  st.markdown('<div class="sidebar-section-title">Sample Candidate Profiles</div>', unsafe_allow_html=True)
  st.caption("Auto-fill role, skills, GitHub & JD:")

  if st.button("🤖 Load ML Engineer Sample", use_container_width=True, type="secondary"):
    load_demo_profile(
      role="Machine Learning Engineer",
      skills="Python, PyTorch, Scikit-learn, SQL, Docker, MLOps, NLP",
      github_user="suryanshagrawal21",
      jd="Seeking a Machine Learning Engineer proficient in Python, PyTorch, Scikit-learn, Docker, Kubernetes, and MLOps to architect and deploy production AI models.",
    )
    st.rerun()

  if st.button("💻 Load Full Stack Sample", use_container_width=True, type="secondary"):
    load_demo_profile(
      role="Full Stack Developer",
      skills="JavaScript, TypeScript, React, Node.js, Express, PostgreSQL, Git, Docker",
      github_user="suryanshagrawal21",
      jd="Looking for a Full Stack Developer skilled in React, Node.js, TypeScript, PostgreSQL, REST APIs, CI/CD, and Docker to build scalable web applications.",
    )
    st.rerun()

  if st.button("📊 Load Data Scientist Sample", use_container_width=True, type="secondary"):
    load_demo_profile(
      role="Data Scientist",
      skills="Python, SQL, Pandas, NumPy, Statistics, Machine Learning, Data Visualization",
      github_user="suryanshagrawal21",
      jd="Data Scientist required with strong foundation in Python, SQL, Pandas, Statistics, Feature Engineering, TensorFlow, and Machine Learning.",
    )
    st.rerun()

  st.markdown('<div class="sidebar-section-title">Engine Parameters</div>', unsafe_allow_html=True)
  semantic_threshold = st.slider(
    "Semantic Match Threshold", min_value=0.50, max_value=0.95, value=0.65, step=0.05
  )
  resume_weight = st.slider(
    "Resume Evidence Weight", min_value=0.1, max_value=0.9, value=0.6, step=0.1
  )
  st.caption(f"Weight split: **Resume {int(round(resume_weight*100))}%** · **GitHub {int(round((1.0 - resume_weight)*100))}%**")

  st.markdown('<div class="sidebar-section-title">Active Engines</div>', unsafe_allow_html=True)
  st.markdown("""
  <div style="background:#f9f7fc; border:1px solid #ece6f4; border-radius:12px; padding:10px 12px; font-size:0.78rem; color:#5b5568; line-height:1.8;">
    <div><span style="color:#735384;">●</span> <b style="color:#1a1523;">SBERT:</b> all-MiniLM-L6-v2</div>
    <div><span style="color:#059669;">●</span> <b style="color:#1a1523;">Scorer:</b> XGBoost + Graph</div>
    <div><span style="color:#2563eb;">●</span> <b style="color:#1a1523;">NLP:</b> spaCy en_core_web_sm</div>
  </div>
  """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Top Workspace Header Bar
# ---------------------------------------------------------------------------

active_page = st.session_state.active_nav

st.markdown(f"""
<header class="mossga-topbar">
  <div class="topbar-left">
    <div class="brand-logo-mark">🎯</div>
    <div>
      <div class="topbar-crumb">Main Menu &rsaquo; {html.escape(active_page)}</div>
      <div class="topbar-title">MoSSGA Workspace <span class="brand-badge">PRO v2.4</span></div>
    </div>
  </div>
  <div class="nav-right">
    <div class="status-live">
      <span class="pulse-dot"></span>
      All Engines Live
    </div>
    <a href="https://github.com/suryanshagrawal21/MoSSGA" target="_blank" class="nav-gh-btn">
      <svg height="14" width="14" viewBox="0 0 16 16" fill="currentColor">
        <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
      </svg>
      GitHub Repo
    </a>
  </div>
</header>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# VIEW 2: Skill Graph & Roles
# ---------------------------------------------------------------------------

def render_skill_graph_view():
  st.markdown("""
  <div class="glass-card">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
      <div>
        <span class="hero-badge">🌐 KNOWLEDGE GRAPH &amp; ROLE BENCHMARKS</span>
        <h2 style="margin:8px 0 4px 0;">Workforce Skill Graph &amp; Ontology Explorer</h2>
        <p style="color:#6b6578; margin:0; font-size:0.94rem;">
          Explore hierarchical skill dependencies, prerequisite chains, and standardized role expectations.
        </p>
      </div>
      <div style="font-size:2.4rem;">🧬</div>
    </div>
  </div>
  """, unsafe_allow_html=True)

  tab_ont1, tab_ont2 = st.tabs(["📋 Role Benchmark Matrix", "🔗 Ontological Prerequisites & Taxonomy"])

  with tab_ont1:
    selected_role = st.selectbox(
      "Select Benchmark Role",
      options=list(ROLE_SKILL_DB.keys()),
      format_func=lambda r: r.title(),
    )

    role_data = ROLE_SKILL_DB[selected_role]
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
      with st.container(border=True):
        st.markdown("#### 🟢 Core Foundations")
        badges = "".join(f'<span class="skill-badge-green">{html.escape(s.title())}</span>' for s in role_data.get("core", []))
        st.markdown(badges or "*None listed*", unsafe_allow_html=True)
    with c2:
      with st.container(border=True):
        st.markdown("#### 🔵 Intermediate Applied")
        badges = "".join(f'<span class="skill-badge-blue">{html.escape(s.title())}</span>' for s in role_data.get("intermediate", []))
        st.markdown(badges or "*None listed*", unsafe_allow_html=True)
    with c3:
      with st.container(border=True):
        st.markdown("#### 🟣 Advanced Architecture")
        badges = "".join(f'<span class="skill-badge">{html.escape(s.title())}</span>' for s in role_data.get("advanced", []))
        st.markdown(badges or "*None listed*", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    role_counts = pd.DataFrame([
      {"Tier": "Core Foundations", "Skills": len(role_data.get("core", []))},
      {"Tier": "Intermediate Applied", "Skills": len(role_data.get("intermediate", []))},
      {"Tier": "Advanced Architecture", "Skills": len(role_data.get("advanced", []))},
    ])
    fig_bench = px.bar(
      role_counts,
      x="Tier",
      y="Skills",
      color="Tier",
      color_discrete_map={
        "Core Foundations": "#10b981",
        "Intermediate Applied": "#3b82f6",
        "Advanced Architecture": "#735384",
      },
    )
    plotly_light_layout(fig_bench, height=320, title=f"Skill Distribution — {selected_role.title()}")
    fig_bench.update_layout(showlegend=False)
    st.plotly_chart(fig_bench, use_container_width=True)

  with tab_ont2:
    kg = SkillKnowledgeGraph()
    nodes_cnt = kg.graph.number_of_nodes()
    edges_cnt = kg.graph.number_of_edges()

    m1, m2, m3 = st.columns(3)
    m1.metric("Ontology Concept Nodes", nodes_cnt)
    m2.metric("Dependency Edges", edges_cnt)
    m3.metric("Taxonomy Categories", len({v.get("type", "skill") for v in SKILL_TAXONOMY.values()}))

    selected_skill = st.selectbox(
      "Select Skill to Inspect Prerequisite Chain",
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
      else '<span style="color:#6b6578; font-size:0.88rem;">No strict prerequisites — foundational skill</span>'
    )
    related_badges = (
      "".join(f'<span class="skill-badge">{html.escape(r.title())}</span>' for r in related)
      if related
      else '<span style="color:#6b6578; font-size:0.88rem;">No direct co-occurring links</span>'
    )

    st.markdown(f"""
    <div class="glass-card" style="margin-top:0.8rem;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <h3 style="margin:0;">{html.escape(selected_skill.title())}</h3>
        <span class="mode-badge mode-full">{html.escape(sk_type)}</span>
      </div>
      <hr style="border-color:#ede8f4; margin:12px 0;" />
      <div style="margin-bottom:14px;">
        <div style="font-weight:700; color:#b91c1c; margin-bottom:6px; font-size:0.88rem;">⚠️ Required Prerequisites</div>
        {prereq_badges}
      </div>
      <div>
        <div style="font-weight:700; color:#6a4878; margin-bottom:6px; font-size:0.88rem;">🔄 Related Technologies</div>
        {related_badges}
      </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# VIEW 3: Pipeline Architecture
# ---------------------------------------------------------------------------

def render_architecture_view():
  st.markdown("""
  <div class="glass-card">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
      <div>
        <span class="hero-badge">🧠 SYSTEM ARCHITECTURE &amp; METHODOLOGY</span>
        <h2 style="margin:8px 0 4px 0;">MoSSGA 5-Stage Intelligence Pipeline</h2>
        <p style="color:#6b6578; margin:0; font-size:0.94rem;">
          Hybrid resume evaluation combining Dense Transformers (Sentence-BERT), Cross-Modal Fusion, and Knowledge Graph Reasoning.
        </p>
      </div>
      <div style="font-size:2.4rem;">⚙️</div>
    </div>
  </div>
  """, unsafe_allow_html=True)

  stages = [
    ("Stage 1: Multi-Modal Ingestion", "📄 PDF/DOCX Parser + 🐙 GitHub Profiler", "Extracts resume sections (education, experience, projects, skills) alongside repository languages and complexity metrics.", "#2563eb"),
    ("Stage 2: Dense Semantic Mapping", "⚡ Sentence-BERT (all-MiniLM-L6-v2) 384d Embeddings", "Projects candidate and job skills into vector space so synonyms like 'ML' ↔ 'Machine Learning' or 'JS' ↔ 'JavaScript' match accurately.", "#735384"),
    ("Stage 3: Cross-Modal Confidence Fusion", "🧬 Source Triangulation & Weighting", "Scores skills higher when verified across both resume claims and real GitHub repository evidence.", "#9333ea"),
    ("Stage 4: Knowledge Graph Reasoning", "🕸️ NetworkX DiGraph Traversal", "Evaluates prerequisite chains and highlights missing foundational competencies before advanced tools.", "#db2777"),
    ("Stage 5: Hybrid Calibrated Scoring", "🎯 Semantic + Graph + XGBoost Regressor", "Combines semantic alignment, graph coverage, and predicted gap severity into a calibrated 0–100 score.", "#059669"),
  ]

  for title, subtitle, desc, color in stages:
    st.markdown(f"""
    <div class="glass-card" style="border-left:4px solid {color}; padding:16px 20px;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h4 style="margin:0;">{html.escape(title)}</h4>
        <span class="kpi-pill pill-plum">ACTIVE STAGE</span>
      </div>
      <div style="color:{color}; font-size:0.88rem; font-weight:700; margin:6px 0 4px 0;">{html.escape(subtitle)}</div>
      <p style="color:#5b5568; font-size:0.88rem; margin:0;">{html.escape(desc)}</p>
    </div>
    """, unsafe_allow_html=True)

  st.markdown("### Why MoSSGA Beats Traditional Keyword ATS")
  comp_df = pd.DataFrame([
    {"Dimension": "Semantic Understanding", "Traditional Keyword ATS": "Exact string matches (misses synonyms)", "MoSSGA Multi-Modal": "384d Dense Vector Cosine + alias normalization"},
    {"Dimension": "Skill Verification", "Traditional Keyword ATS": "Unverified resume keywords", "MoSSGA Multi-Modal": "Cross-validated against GitHub codebases"},
    {"Dimension": "Prerequisite Awareness", "Traditional Keyword ATS": "Flat keyword list", "MoSSGA Multi-Modal": "Graph reasoning identifies missing prerequisites"},
    {"Dimension": "Scoring Calibration", "Traditional Keyword ATS": "Simple keyword counter", "MoSSGA Multi-Modal": "Weighted Semantic + Graph + ML Regressor"},
  ])
  st.dataframe(comp_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# VIEW 4: System Diagnostics
# ---------------------------------------------------------------------------

def render_system_health_view():
  st.markdown("""
  <div class="glass-card">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
      <div>
        <span class="hero-badge">⚡ TELEMETRY &amp; RUNTIME DIAGNOSTICS</span>
        <h2 style="margin:8px 0 4px 0;">System Diagnostics &amp; Service Health</h2>
        <p style="color:#6b6578; margin:0; font-size:0.94rem;">
          Verify NLP transformers, ML artifacts, external API configuration, and live semantic inference latency.
        </p>
      </div>
      <div style="font-size:2.4rem;">📡</div>
    </div>
  </div>
  """, unsafe_allow_html=True)

  c1, c2, c3, c4 = st.columns(4)
  c1.metric("SBERT Encoder", "Ready (384d)", "MiniLM-L6-v2")
  c2.metric("Gap Regressor", "Active", "XGBoost + Heuristic")
  c3.metric("spaCy Core", "Loaded", "en_core_web_sm")
  c4.metric("Deployment", "Cloud Ready", f"Port {os.environ.get('PORT', '8501')}")

  st.markdown("<br>", unsafe_allow_html=True)
  with st.container(border=True):
    st.markdown("### Live Transformer Inference Test")
    if st.button("⚡ Run Live Semantic Latency Benchmark", type="primary"):
      t0 = time.time()
      test_score = calculate_sbert_similarity(
        ["Python developer machine learning"],
        "Python software engineer machine learning",
      )[0]
      elapsed = (time.time() - t0) * 1000
      st.success(f"✓ Inference completed in {elapsed:.1f} ms — Semantic Cosine Score: {test_score:.4f}")

  st.markdown("<br>", unsafe_allow_html=True)
  st.markdown("### Runtime Environment")
  gh_token = os.environ.get("GITHUB_TOKEN")
  env_df = pd.DataFrame([
    {"Variable": "PORT", "Status": os.environ.get("PORT", "8501 (Default)"), "Role": "Web server listening port"},
    {"Variable": "GITHUB_TOKEN", "Status": "Configured (5,000 req/hr)" if gh_token else "Not Set (60 req/hr unauthenticated)", "Role": "GitHub REST API quota"},
    {"Variable": "HF_HUB_DISABLE_SYMLINKS_WARNING", "Status": os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING", "1 (Enabled)"), "Role": "HuggingFace cache setting"},
  ])
  st.dataframe(env_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Navigation Dispatcher
# ---------------------------------------------------------------------------

if active_page == "Skill Graph":
  render_skill_graph_view()
  st.stop()
elif active_page == "Architecture":
  render_architecture_view()
  st.stop()
elif active_page == "System Health":
  render_system_health_view()
  st.stop()


# ---------------------------------------------------------------------------
# VIEW 1: Resume Analyzer Dashboard
# ---------------------------------------------------------------------------

st.markdown("""
<div class="page-header-row">
  <div>
    <h1 class="page-h1">Resume &amp; Skill Gap Analyzer</h1>
    <p class="page-sub">Upload your resume, link GitHub for code verification, and match against any target job description.</p>
  </div>
</div>
<div class="status-bar">
  <div class="status-pill"><span class="status-dot"></span>ATS Section Parser</div>
  <div class="status-pill"><span class="status-dot"></span>SBERT Semantic Matcher</div>
  <div class="status-pill"><span class="status-dot"></span>GitHub Code Verifier</div>
  <div class="status-pill"><span class="status-dot"></span>Knowledge Graph Engine</div>
  <div class="status-pill"><span class="status-dot"></span>Learning Roadmap Builder</div>
</div>
""", unsafe_allow_html=True)

# ── Structured 2-Column Resume Intake Studio ──────────────────────────────
in_left, in_right = st.columns([1.0, 1.1], gap="large")

with in_left:
  with st.container(border=True):
    st.markdown('<div class="input-section-title">1 · Candidate Resume &amp; Code Profile</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
      "Upload Resume (PDF or DOCX)",
      type=["pdf", "docx"],
      accept_multiple_files=True,
    )
    if uploaded_files:
      file_pills = "".join(
        f'<div class="check-row"><span>📄 <b>{html.escape(f.name)}</b></span>'
        f'<span class="kpi-pill pill-green">{max(1, round(f.size / 1024))} KB Ready</span></div>'
        for f in uploaded_files
      )
      st.markdown(file_pills, unsafe_allow_html=True)

    github_input = st.text_input(
      "GitHub Username or URL (Optional)",
      value=st.session_state.github_input_val,
      placeholder="e.g. suryanshagrawal21 or https://github.com/username",
    )
    manual_skills = st.text_input(
      "Additional / Manual Skills (Comma-Separated)",
      value=st.session_state.manual_skills_val,
      placeholder="Python, SQL, Docker, React, PyTorch…",
    )

with in_right:
  with st.container(border=True):
    st.markdown('<div class="input-section-title">2 · Target Role &amp; Job Description</div>', unsafe_allow_html=True)
    target_role = st.text_input(
      "Target Job Role",
      value=st.session_state.target_role_val,
      placeholder="e.g. Machine Learning Engineer, Full Stack Developer",
    )
    jd_input = st.text_area(
      "Paste Job Description (JD)",
      value=st.session_state.jd_input_val,
      height=182,
      placeholder="Paste the job requirements and responsibilities here to compute semantic match score, missing skills, and tailored upskilling roadmap…",
    )

# ── Action Bar ────────────────────────────────────────────────────────────
act_c1, act_c2, act_c3 = st.columns([2.2, 1.3, 0.8], gap="small")
with act_c1:
  use_sbert = st.checkbox(
    "Enable Deep Semantic Matching (SBERT 384d embeddings + synonym resolution)",
    value=True,
  )
with act_c2:
  run_btn = st.button("🔍 Analyze Resume & Skill Gap", use_container_width=True, type="primary")
with act_c3:
  clear_btn = st.button("↺ Reset", use_container_width=True, type="secondary")

if clear_btn:
  load_demo_profile("", "", "", "")
  st.rerun()


# ---------------------------------------------------------------------------
# Run Pipeline & Persist Results
# ---------------------------------------------------------------------------

if run_btn:
  has_resumes = bool(uploaded_files)
  has_role_skills = bool(target_role.strip() or manual_skills.strip())
  has_jd = bool(jd_input.strip())
  has_github = bool(github_input.strip())

  if not has_resumes and not has_role_skills and not has_jd and not has_github:
    st.markdown("""
    <div class="glass-card" style="border-left:4px solid #dc2626;">
      <span class="mode-badge mode-guidance">INPUT NEEDED</span>
      <h3 style="margin:10px 0 6px 0;">Add at least one input to run analysis</h3>
      <p style="margin:0 0 8px 0;">Provide any combination of the following (or pick a <b>Sample Candidate Profile</b> from the left sidebar):</p>
      <ul style="margin:0; padding-left:1.2rem;">
        <li><b>Resume (PDF/DOCX)</b> — Extracts skills, education, experience &amp; projects</li>
        <li><b>GitHub Profile</b> — Verifies practical coding languages &amp; repo complexity</li>
        <li><b>Target Role + Skills</b> — Benchmarks your profile against industry standards</li>
        <li><b>Job Description</b> — Computes ATS + semantic match and missing skill priorities</li>
      </ul>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

  progress_bar = st.progress(0, text="Initializing MoSSGA resume engines...")

  all_resume_skills = []
  resume_text_first = ""
  resume_files_meta = []

  if has_resumes:
    progress_bar.progress(20, text="Parsing uploaded resume documents...")
    for i, file in enumerate(uploaded_files):
      progress_bar.progress(
        20 + int(25 * (i / max(1, len(uploaded_files)))),
        text=f"Extracting text from {file.name}...",
      )
      file_ext = file.name.rsplit(".", 1)[-1]
      with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
        tmp.write(file.getvalue())
        tmp_path = tmp.name

      text = extract_text(tmp_path)
      os.remove(tmp_path)

      resume_files_meta.append({
        "name": file.name,
        "chars": len(text or ""),
        "words": len((text or "").split()),
      })

      if text and not resume_text_first:
        resume_text_first = text

      if text:
        all_resume_skills.extend(extract_skills(text))

    all_resume_skills = list(set(all_resume_skills))

  progress_bar.progress(52, text="Running semantic matching, GitHub verification & hybrid scoring...")

  # When user tests with manual skills or demo preset without a PDF upload,
  # feed manual skills into pipeline so full semantic matching & hybrid scoring execute.
  pipeline_resume_text = resume_text_first
  if not pipeline_resume_text and manual_skills.strip():
    pipeline_resume_text = f"Technical Skills: {manual_skills.strip()}"

  mossga_report = run_mossga_pipeline(
    resume_text=pipeline_resume_text,
    github_input=github_input.strip() if has_github else "",
    jd_text=jd_input.strip() if has_jd else "",
    target_role=target_role.strip() or "General",
  )

  parsed_skills = [s.strip() for s in manual_skills.split(",") if s.strip()] if manual_skills else []
  if mossga_report and mossga_report.get("github_analysis"):
    gh_skills = mossga_report["github_analysis"].get("skills", [])
    parsed_skills = list(set(parsed_skills + gh_skills))
  if all_resume_skills:
    parsed_skills = list(set(parsed_skills + all_resume_skills))
  if not parsed_skills and mossga_report and mossga_report.get("fusion_result"):
    parsed_skills = list(set(mossga_report["fusion_result"].get("fused_skills", [])))

  progress_bar.progress(82, text="Building skill gap roadmap and dashboard insights...")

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

  if has_resumes and has_jd:
    mode_label = "Full Resume + JD Analysis"
    badge_class = "mode-full"
  elif has_resumes or has_github:
    mode_label = "Resume & Profile Audit" if has_resumes else "GitHub Profile Mode"
    badge_class = "mode-partial"
  else:
    mode_label = "Target Profile Mode"
    badge_class = "mode-partial"

  st.session_state.analysis_payload = {
    "mode_label": mode_label,
    "badge_class": badge_class,
    "has_resumes": has_resumes,
    "has_jd": has_jd,
    "has_github": has_github,
    "target_role": target_role.strip() or "General",
    "resume_files_meta": resume_files_meta,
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
    "mossga_report": mossga_report,
  }

  progress_bar.progress(100, text="Analysis complete!")
  progress_bar.empty()


# ---------------------------------------------------------------------------
# Render Results Dashboard OR Helpful First-Time Overview
# ---------------------------------------------------------------------------

payload = st.session_state.analysis_payload

if not payload:
  st.markdown("""
  <div class="empty-state">
    <span class="empty-state-icon">📄</span>
    <h3 style="margin:0 0 6px 0;">Ready to Analyze Your Resume</h3>
    <p class="empty-state-text" style="margin:0 auto; max-width:620px;">
      Upload a PDF or DOCX resume above, optionally enter your GitHub username, paste a target job description,
      and click <b>Analyze Resume &amp; Skill Gap</b> — or pick a <b>Sample Candidate Profile</b> in the sidebar to preview instantly.
    </p>
  </div>
  """, unsafe_allow_html=True)

  p1, p2, p3 = st.columns(3, gap="medium")
  with p1:
    st.markdown("""
    <div class="kpi-card">
      <div class="kpi-top"><span class="kpi-label">01 · Resume Health</span><span class="kpi-icon">📋</span></div>
      <div style="font-weight:700; color:#1a1523; margin-bottom:4px;">ATS Section &amp; Skill Extraction</div>
      <div style="font-size:0.84rem; color:#6b6578;">Automatically audits Education, Experience, Projects, and normalized technical skills.</div>
    </div>
    """, unsafe_allow_html=True)
  with p2:
    st.markdown("""
    <div class="kpi-card">
      <div class="kpi-top"><span class="kpi-label">02 · Semantic Matching</span><span class="kpi-icon">🎯</span></div>
      <div style="font-weight:700; color:#1a1523; margin-bottom:4px;">Beyond Exact Keywords</div>
      <div style="font-size:0.84rem; color:#6b6578;">Uses 384d Sentence-BERT embeddings + Knowledge Graph to catch synonyms and missing prerequisites.</div>
    </div>
    """, unsafe_allow_html=True)
  with p3:
    st.markdown("""
    <div class="kpi-card">
      <div class="kpi-top"><span class="kpi-label">03 · Code Verification</span><span class="kpi-icon">🐙</span></div>
      <div style="font-weight:700; color:#1a1523; margin-bottom:4px;">Cross-Modal GitHub Proof</div>
      <div style="font-size:0.84rem; color:#6b6578;">Triangulates resume claims with public repositories, languages, and project complexity.</div>
    </div>
    """, unsafe_allow_html=True)
  st.stop()


# ── Extract Persisted Payload ─────────────────────────────────────────────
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

mossga_score = float(mossga_report.get("mossga_score", 0) or 0)
match_pct = float(sem_match.get("match_percentage", 0) or 0)
matched_list = sem_match.get("matched_skills", []) or []
missing_detailed = gap_data.get("missing_with_severity", []) or []
validated_cnt = int(fusion_stats.get("validated_count", 0) or 0)

# Resume completeness calculation
sections_present = 0
has_edu = bool(resume_analysis.get("education"))
has_exp = bool(resume_analysis.get("experience"))
has_proj = bool(resume_analysis.get("projects"))
has_sk = bool(parsed_skills)
if has_resumes:
  sections_present = sum([has_edu, has_exp, has_proj, has_sk])
  completeness_pct = int(round((sections_present / 4) * 100))
else:
  sections_present = 1 if has_sk else 0
  completeness_pct = 100 if has_sk else 0

tier_text, tier_pill = score_tier_badge(mossga_score if has_jd else completeness_pct)

# ── Report Header + Export JSON ───────────────────────────────────────────
rh1, rh2 = st.columns([3.2, 1.0])
with rh1:
  st.markdown(f"""
  <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:0.6rem 0 0.8rem 0;">
    <span class="mode-badge {payload['badge_class']}">{html.escape(payload['mode_label'].upper())}</span>
    <span style="font-size:0.9rem; color:#1a1523; font-weight:700;">Target: {html.escape(target_role_disp)}</span>
    <span style="font-size:0.84rem; color:#6b6578;">· Candidate Level: <b style="color:#6a4878;">{html.escape(level)}</b></span>
  </div>
  """, unsafe_allow_html=True)
with rh2:
  export_obj = {
    "target_role": target_role_disp,
    "estimated_level": level,
    "detected_skills": parsed_skills,
    "missing_skills_role_db": missing_skills,
    "mossga_score": mossga_score,
    "semantic_match_percentage": match_pct,
    "hybrid_scoring": hybrid,
    "gap_analysis": gap_data,
  }
  st.download_button(
    "📥 Export Report (JSON)",
    data=json.dumps(export_obj, indent=2),
    file_name=f"mossga_resume_report_{target_role_disp.lower().replace(' ', '_')}.json",
    mime="application/json",
    use_container_width=True,
  )

# ── Top 4 Matchire KPI Cards ──────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4, gap="medium")

with k1:
  display_score = f"{mossga_score:.1f}" if has_jd else f"{completeness_pct}"
  score_label = "Resume ATS Score" if has_jd else "Profile Readiness"
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">{score_label}</span><span class="kpi-icon">🎯</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{display_score}</span><span class="kpi-unit">/100</span></div>
      <span class="kpi-pill {tier_pill}">{tier_text}</span>
    </div>
    <div class="kpi-foot">{"Calibrated semantic + graph + ML score" if has_jd else "Add a JD to unlock full ATS match"}</div>
  </div>
  """, unsafe_allow_html=True)

with k2:
  jd_total = len(matched_list) + len(missing_detailed)
  match_pill = "pill-green" if match_pct >= 70 else ("pill-amber" if match_pct >= 45 else "pill-red")
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">JD Skill Alignment</span><span class="kpi-icon">✨</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{match_pct:.0f}%</span></div>
      <span class="kpi-pill {match_pill}">{len(matched_list)}/{jd_total if jd_total else 0} matched</span>
    </div>
    <div class="kpi-foot">{"Weighted Sentence-BERT skill similarity" if has_jd else "Paste a Job Description to score"}</div>
  </div>
  """, unsafe_allow_html=True)

with k3:
  sec_pill = "pill-green" if sections_present >= 3 else ("pill-amber" if sections_present >= 2 else "pill-plum")
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">Resume Sections</span><span class="kpi-icon">📄</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{completeness_pct}%</span></div>
      <span class="kpi-pill {sec_pill}">{sections_present}/4 found</span>
    </div>
    <div class="kpi-foot">{"Education · Experience · Projects · Skills" if has_resumes else "Upload PDF/DOCX for section audit"}</div>
  </div>
  """, unsafe_allow_html=True)

with k4:
  st.markdown(f"""
  <div class="kpi-card">
    <div class="kpi-top"><span class="kpi-label">Skill Inventory</span><span class="kpi-icon">🛠️</span></div>
    <div class="kpi-main">
      <div><span class="kpi-val">{len(parsed_skills)}</span><span class="kpi-unit">skills</span></div>
      <span class="kpi-pill pill-plum">{validated_cnt} verified</span>
    </div>
    <div class="kpi-foot">{len(missing_skills)} target role gaps identified</div>
  </div>
  """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Visualization Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
  "📋 Resume Overview",
  "🎯 Skill Gap & JD Match",
  "🐙 GitHub Proof",
  "🧬 Cross-Modal Fusion",
  "💡 Action Plan & Roadmap",
])

# --- TAB 1: Resume Overview ---
with tab1:
  # Matchire-style Resume Health + Alignment Split Row
  ov_left, ov_right = st.columns([1.15, 1.0], gap="large")

  with ov_left:
    with st.container(border=True):
      st.markdown("""
      <div class="panel-header">
        <div>
          <div class="panel-title">Resume Health &amp; Score Breakdown</div>
          <div class="panel-sub">Semantic alignment, ontology coverage &amp; ML readiness</div>
        </div>
        <span class="kpi-pill pill-plum">MoSSGA Engine</span>
      </div>
      """, unsafe_allow_html=True)

      g_col, b_col = st.columns([0.9, 1.25], gap="medium")
      with g_col:
        gauge_score = mossga_score if has_jd else float(completeness_pct)
        st.plotly_chart(build_score_donut(gauge_score), use_container_width=True, config={"displayModeBar": False})
      with b_col:
        sem_comp = float(hybrid.get("semantic_score", match_pct) or 0)
        graph_comp = float(hybrid.get("graph_score", 0) or 0)
        ml_comp = float(hybrid.get("ml_score", 0) or 0)
        if not has_jd:
          # Show profile readiness breakdown when JD isn't pasted yet
          sem_comp = 100.0 if has_sk else 0.0
          graph_comp = float(completeness_pct)
          ml_comp = min(100.0, len(parsed_skills) * 8.0)
          bars_html = (
            health_bar_html("Skill Extraction Signal", sem_comp, "#735384")
            + health_bar_html("Resume Section Completeness", graph_comp, "#2563eb")
            + health_bar_html("Skill Breadth Index", ml_comp, "#059669")
          )
        else:
          bars_html = (
            health_bar_html("Semantic Compatibility", sem_comp, "#735384")
            + health_bar_html("Knowledge Graph Coverage", graph_comp, "#2563eb")
            + health_bar_html("ML Readiness Score", ml_comp, "#059669")
          )
        st.markdown(f'<div style="padding-top:10px;">{bars_html}</div>', unsafe_allow_html=True)

  with ov_right:
    with st.container(border=True):
      st.markdown("""
      <div class="panel-header">
        <div>
          <div class="panel-title">ATS Resume Section Checklist</div>
          <div class="panel-sub">Core sections &amp; critical role gaps</div>
        </div>
      </div>
      """, unsafe_allow_html=True)

      checklist_items = [
        ("🎓 Education Section", has_edu if has_resumes else False, "Detected" if has_edu else ("Not found" if has_resumes else "Upload Resume")),
        ("💼 Work / Internship Experience", has_exp if has_resumes else False, f"{len(resume_analysis.get('experience', []))} entries" if has_exp else ("Not found" if has_resumes else "Upload Resume")),
        ("🚀 Projects Portfolio", has_proj if has_resumes else False, f"{len(resume_analysis.get('projects', []))} entries" if has_proj else ("Not found" if has_resumes else "Upload Resume")),
        ("🛠️ Technical Skills", has_sk, f"{len(parsed_skills)} detected" if has_sk else "Missing"),
      ]
      chk_html = ""
      for lbl, ok, status_txt in checklist_items:
        pill_cls = "pill-green" if ok else "pill-amber"
        chk_html += f'<div class="check-row"><span style="color:#1a1523; font-weight:600;">{lbl}</span><span class="kpi-pill {pill_cls}">{html.escape(status_txt)}</span></div>'
      st.markdown(chk_html, unsafe_allow_html=True)

      if missing_skills:
        top_missing = "".join(f'<span class="skill-badge-red">{html.escape(s)}</span>' for s in missing_skills[:6])
        st.markdown(f'<div style="margin-top:8px;"><span style="font-size:0.78rem; font-weight:700; color:#b91c1c;">TOP MISSING ROLE SKILLS:</span><br>{top_missing}</div>', unsafe_allow_html=True)

  # Extracted Resume Sections (if uploaded)
  if has_resumes and resume_analysis:
    st.markdown("### 📄 Extracted Resume Breakdown")
    sec1, sec2, sec3 = st.columns(3, gap="medium")
    with sec1:
      with st.container(border=True):
        st.markdown("**🎓 Education**")
        for e in (resume_analysis.get("education") or ["No education lines detected"]):
          st.markdown(f"<div style='color:#4a4458; font-size:0.86rem; padding:3px 0;'>• {html.escape(str(e))}</div>", unsafe_allow_html=True)
    with sec2:
      with st.container(border=True):
        st.markdown("**💼 Experience**")
        for e in (resume_analysis.get("experience") or ["No experience lines detected"])[:5]:
          st.markdown(f"<div style='color:#4a4458; font-size:0.86rem; padding:3px 0;'>• {html.escape(str(e))}</div>", unsafe_allow_html=True)
    with sec3:
      with st.container(border=True):
        st.markdown("**🚀 Projects**")
        for p in (resume_analysis.get("projects") or ["No project lines detected"])[:5]:
          st.markdown(f"<div style='color:#4a4458; font-size:0.86rem; padding:3px 0;'>• {html.escape(str(p))}</div>", unsafe_allow_html=True)

  # Skills Detected
  st.markdown("### 🏷️ Detected Skills Inventory")
  if parsed_skills:
    badges = "".join(f'<span class="skill-badge">{html.escape(s)}</span>' for s in parsed_skills)
    st.markdown(f'<div class="glass-card" style="padding:16px;">{badges}</div>', unsafe_allow_html=True)
  else:
    st.markdown('<div class="empty-state"><span class="empty-state-icon">🔍</span><div class="empty-state-text">No skills detected. Upload a resume or enter skills manually.</div></div>', unsafe_allow_html=True)

  # Document-level TF-IDF vs SBERT scores
  if payload["tfidf_score"] is not None:
    st.markdown("### 📊 Full-Document Similarity Benchmark")
    sc1, sc2 = st.columns(2)
    sc1.metric("TF-IDF Keyword Cosine Similarity", f"{payload['tfidf_score']:.4f}")
    sc2.metric("SBERT Deep Semantic Similarity", f"{payload['sbert_score']:.4f}")


# --- TAB 2: Skill Gap & JD Match ---
with tab2:
  if sem_match:
    gap_score = float(gap_data.get("gap_score", 0) or 0)
    gap_severity = gap_data.get("gap_severity", "N/A")
    sev_col = "col-green" if gap_severity == "Low" else ("col-yellow" if gap_severity == "Medium" else "col-red")

    sm1, sm2, sm3, sm4 = st.columns(4, gap="medium")
    with sm1:
      st.markdown(f'<div class="score-card"><span class="score-val {score_color(match_pct)}">{match_pct:.1f}%</span><span class="score-lbl">Semantic Match Rate</span></div>', unsafe_allow_html=True)
    with sm2:
      st.markdown(f'<div class="score-card"><span class="score-val {score_color(100 - gap_score)}">{gap_score:.1f}%</span><span class="score-lbl">Skill Gap Score</span></div>', unsafe_allow_html=True)
    with sm3:
      st.markdown(f'<div class="score-card"><span class="score-val {sev_col}">{html.escape(str(gap_severity))}</span><span class="score-lbl">Gap Severity</span></div>', unsafe_allow_html=True)
    with sm4:
      st.markdown(f'<div class="score-card"><span class="score-val {score_color(mossga_score)}">{mossga_score:.1f}</span><span class="score-lbl">Hybrid Score</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    mg_left, mg_right = st.columns(2, gap="large")

    with mg_left:
      st.markdown("### ✅ Matched JD Requirements")
      if matched_list:
        for m in matched_list:
          sim = float(m.get("similarity", 0))
          match_type = m.get("match_type", "semantic")
          pill_cls = "pill-green" if sim >= 0.8 else ("pill-amber" if sim >= 0.6 else "pill-plum")
          type_label = "Exact" if match_type == "exact" else "Semantic"
          st.markdown(f"""
          <div class="match-row">
            <div>
              <b style="color:#1a1523;">{html.escape(m['jd_skill'].title())}</b>
              <span style="color:#8f889c; margin:0 6px;">&rarr;</span>
              <span style="color:#6a4878; font-weight:600;">{html.escape(m['candidate_skill'].title())}</span>
              <span class="kpi-pill pill-plum" style="margin-left:6px;">{type_label}</span>
            </div>
            <span class="kpi-pill {pill_cls}">{sim:.0%}</span>
          </div>""", unsafe_allow_html=True)
      else:
        st.info("No matched skills above threshold.")

    with mg_right:
      st.markdown("### ⚠️ Missing Skills & Graph Reasoning")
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
            f"<div style='margin-top:8px; font-size:0.82rem; color:#b91c1c; background:#fef2f2; padding:6px 10px; border-radius:8px;'>"
            f"<b>Missing Prerequisites:</b> {html.escape(', '.join(p.title() for p in prereqs))}</div>"
            if prereqs else ""
          )
          st.markdown(f"""
          <div class="glass-card" style="padding:14px 16px; border-left:4px solid {sev_border};">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <b style="color:#1a1523; font-size:1rem;">{html.escape(skill_name.title())}</b>
              <span class="kpi-pill {sev_pill}">{html.escape(sev)} · Priority {importance}</span>
            </div>
            <p style="color:#5b5568; font-size:0.88rem; margin:8px 0 0 0;">{html.escape(insight)}</p>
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
        st.success("Great alignment! No critical missing skills detected for this JD.")

    # Light-themed Semantic Similarity Heatmap
    sim_matrix = sem_match.get("similarity_matrix", [])
    jd_resolved = sem_match.get("jd_resolved", [])
    cand_resolved = sem_match.get("candidate_resolved", [])
    if sim_matrix and len(sim_matrix) <= 20 and len(sim_matrix[0]) <= 20:
      st.markdown("### 🗺️ JD vs Candidate Skill Similarity Matrix")
      fig_heat = go.Figure(data=go.Heatmap(
        z=sim_matrix,
        x=[s.title() for s in cand_resolved[:20]],
        y=[s.title() for s in jd_resolved[:20]],
        colorscale=[[0, "#f6f4fb"], [0.45, "#dfd3ee"], [0.75, "#9b7fa8"], [1, "#735384"]],
        text=[[f"{v:.2f}" for v in row] for row in sim_matrix],
        texttemplate="%{text}",
        textfont=dict(size=10, color="#1a1523"),
      ))
      plotly_light_layout(fig_heat, height=460, title="Semantic Skill Cosine Similarity")
      fig_heat.update_layout(xaxis_title="Candidate Skills", yaxis_title="Job Requirements")
      st.plotly_chart(fig_heat, use_container_width=True)

  elif fusion_data.get("fused_skills"):
    st.info("Paste a Job Description in the intake panel above to see semantic JD matching and skill gap severity.")
    fused = fusion_data.get("fused_skills", [])
    skill_html = "".join(f'<span class="skill-badge">{html.escape(s.title())}</span>' for s in fused)
    st.markdown(f'<div class="glass-card">{skill_html}</div>', unsafe_allow_html=True)
  else:
    st.markdown('<div class="empty-state"><span class="empty-state-icon">🎯</span><div class="empty-state-text">Provide a resume/skills and a job description to generate a semantic skill gap matrix.</div></div>', unsafe_allow_html=True)


# --- TAB 3: GitHub Proof ---
with tab3:
  gh = mossga_report.get("github_analysis")
  if gh:
    if gh.get("status") == "success":
      profile = gh.get("profile", {})
      st.markdown(f"""
      <div class="glass-card">
        <div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">
          <img src="{html.escape(profile.get('avatar_url', ''))}" style="width:62px; height:62px; border-radius:50%; border:2px solid #d7c7ea;" />
          <div>
            <div style="font-size:1.2rem; font-weight:800; color:#1a1523;">{html.escape(profile.get('name') or profile.get('username', ''))}</div>
            <div style="color:#6b6578; font-size:0.86rem;">@{html.escape(profile.get('username', ''))} · {profile.get('public_repos', 0)} public repos · {profile.get('followers', 0)} followers</div>
            <div style="color:#8f889c; font-size:0.84rem; margin-top:2px;">{html.escape(profile.get('bio') or 'No bio')}</div>
          </div>
        </div>
      </div>
      """, unsafe_allow_html=True)

      metrics = gh.get("contribution_metrics", {})
      gm1, gm2, gm3, gm4 = st.columns(4)
      gm1.metric("Repos Analyzed", gh.get("repos_analyzed", 0))
      gm2.metric("Total Stars", metrics.get("total_stars", 0))
      gm3.metric("Languages", metrics.get("language_diversity", 0))
      gm4.metric("Avg Complexity", f"{metrics.get('avg_project_complexity', 0)}%")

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
        plotly_light_layout(fig_lang, height=340, title="Top Languages by Repository Volume")
        st.plotly_chart(fig_lang, use_container_width=True)

      gh_skills = gh.get("skills", [])
      if gh_skills:
        st.markdown("### Skills Inferred from GitHub")
        skill_sources = gh.get("skill_sources", {})
        src_cols = st.columns(3, gap="medium")
        with src_cols[0]:
          with st.container(border=True):
            st.markdown("**From Languages**")
            badges = "".join(f'<span class="skill-badge">{html.escape(s)}</span>' for s in skill_sources.get("from_languages", []))
            st.markdown(badges or "*None*", unsafe_allow_html=True)
        with src_cols[1]:
          with st.container(border=True):
            st.markdown("**From Topics**")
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
                <b style="color:#1a1523; font-size:0.98rem;">{html.escape(proj['name'])}</b>
                <span style="color:#6b6578; margin-left:10px; font-size:0.82rem;">⭐ {proj.get('stargazers_count', 0)} &nbsp;🍴 {proj.get('forks_count', 0)}</span>
              </div>
              <span style="color:{bar_color}; font-weight:700; font-size:0.88rem;">{complexity:.0f}%</span>
            </div>
            <div class="health-bar-track" style="height:6px; margin-bottom:7px;">
              <div class="health-bar-fill" style="background:{bar_color}; width:{min(100, complexity)}%;"></div>
            </div>
            <span style="color:#5b5568; font-size:0.84rem;">{html.escape((proj.get('description') or 'No description')[:140])}</span>
          </div>""", unsafe_allow_html=True)

    elif gh.get("status") == "no_repos":
      st.warning("GitHub profile found, but no public repositories were available to analyze.")
    else:
      st.error("Could not fetch GitHub profile. Check the username/URL or API rate limit.")
  else:
    st.markdown('<div class="empty-state"><span class="empty-state-icon">🐙</span><div class="empty-state-text">Enter a GitHub username or URL in the intake panel to verify coding skills from public repositories.</div></div>', unsafe_allow_html=True)


# --- TAB 4: Cross-Modal Fusion ---
with tab4:
  if fusion_data and fusion_data.get("fused_skills"):
    val = fusion_data.get("validation_summary", {})
    fm1, fm2, fm3, fm4 = st.columns(4)
    fm1.metric("Unique Skills", fusion_stats.get("total_unique", 0))
    fm2.metric("Cross-Validated", fusion_stats.get("validated_count", 0))
    fm3.metric("Validation Rate", f"{fusion_stats.get('validation_rate', 0)}%")
    fm4.metric("Sources", f"R:{fusion_stats.get('resume_skill_count', 0)} · G:{fusion_stats.get('github_skill_count', 0)}")

    if mossga_report.get("fusion_summary"):
      st.info(mossga_report["fusion_summary"])

    comp1, comp2, comp3 = st.columns(3, gap="medium")
    with comp1:
      with st.container(border=True):
        st.markdown("#### ✅ Verified in Both")
        items = val.get("both_sources", [])
        if items:
          for s in items:
            conf = fusion_data.get("confidence_scores", {}).get(s, 0)
            st.markdown(f'<div class="source-item source-both"><span>{html.escape(s.title())}</span><span>{conf}</span></div>', unsafe_allow_html=True)
        else:
          st.caption("No overlapping skills found yet.")

    with comp2:
      with st.container(border=True):
        st.markdown("#### 📄 Resume Only")
        items = val.get("resume_only", [])
        if items:
          for s in items:
            conf = fusion_data.get("confidence_scores", {}).get(s, 0)
            st.markdown(f'<div class="source-item source-resume"><span>{html.escape(s.title())}</span><span>{conf}</span></div>', unsafe_allow_html=True)
        else:
          st.caption("No resume-only skills.")

    with comp3:
      with st.container(border=True):
        st.markdown("#### 🐙 GitHub Only (Add to Resume)")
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
      plotly_light_layout(fig_conf, height=360, title="Top Skill Confidence Scores")
      st.plotly_chart(fig_conf, use_container_width=True)
  else:
    st.markdown('<div class="empty-state"><span class="empty-state-icon">🧬</span><div class="empty-state-text">Provide a resume and/or GitHub profile to inspect cross-modal skill confidence fusion.</div></div>', unsafe_allow_html=True)


# --- TAB 5: Action Plan & Roadmap ---
with tab5:
  recs = mossga_report.get("recommendations") or {}
  skill_recs = recs.get("skill_recommendations", [])
  career_path_data = mossga_report.get("career_path") or {}

  if skill_recs:
    st.markdown("### 📚 Priority Upskilling & Courses")
    for rec in skill_recs:
      imp = rec.get("importance", "Medium")
      imp_pill = "pill-red" if imp == "Critical" else ("pill-amber" if imp == "Important" else "pill-plum")
      courses_links = " · ".join(
        f'<a href="{html.escape(c.get("url", "#"))}" target="_blank" style="color:#6a4878; font-weight:600; text-decoration:none;">{html.escape(c["title"])}</a> <span style="color:#8f889c;">({html.escape(c["platform"])})</span>'
        for c in rec.get("courses", [])
      )
      st.markdown(f"""
      <div class="glass-card" style="padding:15px 18px;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <b style="color:#1a1523; font-size:1.02rem;">{html.escape(rec['skill'].title())}</b>
          <span class="kpi-pill {imp_pill}">{html.escape(imp)}</span>
        </div>
        <p style="color:#5b5568; font-size:0.88rem; margin:6px 0;">{html.escape(rec['action'])}</p>
        <div style="font-size:0.84rem;">🎓 {courses_links}</div>
      </div>""", unsafe_allow_html=True)

  if career_path_data.get("next_skills"):
    st.markdown("### 🔮 Next Best Skills (Knowledge Graph)")
    ns_html = "".join(f'<span class="skill-badge-green">{html.escape(s.title())}</span>' for s in career_path_data["next_skills"])
    st.markdown(f'<div class="glass-card" style="padding:14px;">{ns_html}</div>', unsafe_allow_html=True)

  if recs.get("career_steps") or recs.get("improvement_areas"):
    st.markdown("### 🧭 Personalized Action Steps")
    with st.container(border=True):
      for step in recs.get("career_steps", []):
        st.markdown(step)
      for area in recs.get("improvement_areas", []):
        st.markdown(area)

  if roadmap:
    st.markdown("### 🛤️ Structured Learning Roadmap")
    for step in roadmap:
      level_key = "beginner" if "Beginner" in step["level"] else ("intermediate" if "Intermediate" in step["level"] else "advanced")
      color_map = {"beginner": "#059669", "intermediate": "#735384", "advanced": "#2563eb"}
      c = color_map[level_key]
      st.markdown(f"""
      <div class="roadmap-card roadmap-{level_key}">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <b style="color:{c};">{html.escape(step['level'])}</b>
          <span class="kpi-pill pill-plum">{html.escape(step['timeline'])}</span>
        </div>
        <div style="color:#1a1523; font-size:0.92rem; font-weight:600; margin-bottom:4px;">{html.escape(step['focus'])}</div>
        <div style="color:#5b5568; font-size:0.83rem;">📦 {html.escape(', '.join(step['technologies']))}</div>
        <div style="color:#6b6578; font-size:0.81rem; margin-top:4px;">📖 {html.escape(step['resources'])}</div>
      </div>""", unsafe_allow_html=True)

  if job_recs:
    st.markdown("### 💼 Recommended Roles for Your Profile")
    for job in job_recs:
      m_pct = job.get("match_percent", "—")
      st.markdown(f"""
      <div class="glass-card" style="padding:15px 18px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <b style="color:#1a1523; font-size:1.02rem;">{html.escape(job['role'])}</b>
          <span class="kpi-pill pill-green">{m_pct}% match</span>
        </div>
        <span style="color:#5b5568; font-size:0.88rem;">{html.escape(job['reason'])}</span>
      </div>""", unsafe_allow_html=True)

  if parsed_skills:
    st.markdown("### 💡 Career Guidance")
    st.info(generate_career_guidance(level, target_role_disp))

  if not skill_recs and not roadmap and not job_recs:
    st.markdown('<div class="empty-state"><span class="empty-state-icon">💡</span><div class="empty-state-text">Add a resume + job description to unlock tailored courses and career steps.</div></div>', unsafe_allow_html=True)
