"""Universal Employee Attrition Prediction — Interactive Streamlit Dashboard.

Upload ANY company's employee CSV or Excel file to automatically analyze columns,
train and benchmark 3 ML models, uncover plain-English turnover drivers, and run
real-time "What-If" retention risk predictions.
"""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from ml_engine import (
    DatasetAnalysis,
    FeatureSchema,
    ModelMetrics,
    TrainingBundle,
    _clean_string_value,
    _encode_target_series,
    _is_bool_series,
    _is_datetime_series,
    _is_numeric_series,
    _prepare_categorical_series,
    _prepare_numeric_series,
    analyze_dataset,
    bundle_to_bytes,
    get_target_values,
    guess_positive_value,
    load_dataset,
    predict_employee,
    score_dataframe,
    train_models,
)

# ---------------------------------------------------------------------------
# Page Config & Design Tokens
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Universal Employee Attrition AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "navy": "#0F172A",
    "slate": "#1E293B",
    "indigo": "#4F46E5",
    "indigo_soft": "#EEF2FF",
    "teal": "#0D9488",
    "teal_soft": "#ECFDF5",
    "amber": "#D97706",
    "amber_soft": "#FFFBEB",
    "coral": "#E11D48",
    "coral_soft": "#FFF1F2",
    "muted": "#64748B",
    "text": "#0F172A",
    "border": "#E2E8F0",
    "surface": "#FFFFFF",
    "canvas": "#F4F6FA",
}

MODEL_COLORS = {
    "Logistic Regression": "#0D9488",
    "Random Forest": "#4F46E5",
    "XGBoost": "#E11D48",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background-color: #F4F6FA;
    color: #0F172A;
}

/* Hide Deploy button in top header bar */
[data-testid="stAppDeployButton"],
.stAppDeployButton,
.stDeployButton {
    display: none !important;
}

/* Main container spacing — works across Streamlit 1.3x–1.69+ */
.block-container,
[data-testid="stMainBlockContainer"] {
    padding-top: 3.1rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
    width: 100% !important;
}

/* Light top header bar matching canvas (fixes dark bar & Deploy contrast) */
header[data-testid="stHeader"] {
    background: rgba(244, 246, 250, 0.92) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid rgba(226, 232, 240, 0.7);
}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] a,
header[data-testid="stHeader"] span {
    color: #334155 !important;
}

/* Sidebar styling — sleek dark slate with HIGH-CONTRAST crisp white text boxes */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #162238 100%);
    border-right: 1px solid #1E293B;
}

/* Only color sidebar labels/headings/prose light — NEVER poison white inputs, chips, or popovers */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown strong,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] span,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary span,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label span {
    color: #F1F5F9 !important;
}

section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] span,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] strong {
    color: #CBD5E1 !important;
}

/* File uploader container */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.06);
    border: 1.5px dashed rgba(148, 163, 184, 0.55);
    border-radius: 12px;
    padding: 0.55rem;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: transparent !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #334155 !important;
    color: #FFFFFF !important;
    border: 1px solid #64748B !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    font-size: 0.72rem !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.35 !important;
    color: #E2E8F0 !important;
}

/* Uploaded file chip (white box): FORCE dark crisp text & visible icon! */
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {
    color: #0F172A !important;
    fill: #0F172A !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    padding: 0.35rem 0.55rem !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"] {
    color: #0F172A !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] small {
    color: #334155 !important;
    font-weight: 500 !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDeleteBtn"] button,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDeleteBtn"] svg {
    background: transparent !important;
    color: #334155 !important;
    fill: #334155 !important;
    border: none !important;
}

/* UNIVERSAL HIGH-CONTRAST RULE for EVERY text box, selectbox, number input,
   multiselect, textarea, and dropdown option across BOTH sidebar & main page */
input,
textarea,
[data-baseweb="input"],
[data-baseweb="input"] input,
[data-baseweb="textarea"],
[data-baseweb="textarea"] textarea,
[data-baseweb="select"] > div,
[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] button,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stMultiSelect"] input,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="tag"] span {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    caret-color: #0F172A !important;
}

[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1.5px solid #94A3B8 !important;
    border-radius: 10px !important;
}

/* Dropdown arrows & clear icons clearly visible */
[data-baseweb="select"] svg,
[data-testid="stSelectbox"] svg,
[data-testid="stNumberInput"] button svg,
[data-testid="stMultiSelect"] svg {
    color: #1E293B !important;
    fill: #1E293B !important;
}

/* Selected value chips inside multiselect */
[data-baseweb="tag"] {
    background-color: #EEF2FF !important;
    border: 1px solid #C7D2FE !important;
}

[data-baseweb="tag"] span {
    color: #1E1B4B !important;
    -webkit-text-fill-color: #1E1B4B !important;
    font-weight: 600 !important;
}

/* Placeholder text legible yet clearly subordinate */
input::placeholder,
textarea::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1 !important;
}

/* Dropdown popover menus (always crisp white with dark ink text) */
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"],
li[role="option"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}

li[role="option"] *,
ul[role="listbox"] * {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: #EEF2FF !important;
    color: #1E1B4B !important;
}

/* Number input +/- buttons */
[data-testid="stNumberInput"] button {
    background-color: #F1F5F9 !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
}

/* Help (?) tooltip icon inside dark sidebar */
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {
    color: #CBD5E1 !important;
    fill: #CBD5E1 !important;
}

/* Main area text contrast boost */
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] {
    color: #334155 !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #0F172A !important;
}

[data-testid="stMetricDelta"] {
    color: #334155 !important;
}

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
[data-testid="stRadio"] label span {
    color: #0F172A !important;
    font-weight: 600 !important;
}

/* Style Plotly chart containers directly as crisp white cards (no broken empty divs!) */
[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 0.65rem 0.75rem 0.35rem 0.75rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.75rem;
}

/* Slider value text crisp dark */
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #0F172A !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"],
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #F8FAFC !important;
}

/* Expander header contrast on main canvas */
[data-testid="stExpander"] summary {
    color: #0F172A !important;
    font-weight: 600 !important;
}

/* Keep main-canvas captions readable */
[data-testid="stCaptionContainer"] p {
    color: #334155 !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.65rem 1rem !important;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.35) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(79, 70, 229, 0.45) !important;
}

section[data-testid="stSidebar"] .stDownloadButton > button {
    background: #0D9488 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.25) !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(30, 41, 59, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.3) !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background: rgba(30, 41, 59, 0.92) !important;
    color: #F8FAFC !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    color: #CBD5E1 !important;
    fill: #CBD5E1 !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    background: rgba(15, 23, 42, 0.45) !important;
}

section[data-testid="stSidebar"] [data-testid="stAlert"],
section[data-testid="stSidebar"] [data-testid="stAlertContainer"] {
    background: rgba(30, 41, 59, 0.92) !important;
    border: 1px solid rgba(129, 140, 248, 0.4) !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] *,
section[data-testid="stSidebar"] [data-testid="stAlertContainer"] * {
    color: #F1F5F9 !important;
}

/* Sidebar step label */
.sidebar-step {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #818CF8 !important;
    margin-top: 0.9rem;
    margin-bottom: 0.25rem;
}

.sidebar-brand {
    padding: 0.25rem 0 0.75rem 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    margin-bottom: 0.75rem;
}

.sidebar-brand-title {
    font-size: 1.1rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    margin: 0;
}

.sidebar-brand-sub {
    font-size: 0.78rem;
    color: #94A3B8 !important;
    margin-top: 0.2rem;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(125deg, #0F172A 0%, #1E3A5F 55%, #312E81 100%);
    border-radius: 20px;
    padding: 1.85rem 2.2rem;
    color: #FFFFFF;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.14);
    margin-bottom: 1.35rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    flex-wrap: nowrap;
}

.hero-content {
    flex: 1 1 auto;
    min-width: 0;
}

@media (max-width: 960px) {
    .hero-banner {
        flex-wrap: wrap;
        padding: 1.5rem 1.4rem;
    }
}

.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    margin: 0;
    line-height: 1.15;
    color: #FFFFFF;
}

.hero-subtitle {
    font-size: 0.96rem;
    color: #CBD5E1;
    margin-top: 0.45rem;
    margin-bottom: 0;
    max-width: 720px;
    line-height: 1.5;
}

.hero-status-pill {
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(8px);
    padding: 0.9rem 1.25rem;
    border-radius: 14px;
    min-width: 220px;
    flex: 0 0 auto;
}

.hero-status-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    font-weight: 600;
}

.hero-status-value {
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-top: 0.2rem;
}

/* KPI Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    border-top: 4px solid #4F46E5;
    height: 100%;
}

.kpi-teal { border-top-color: #0D9488; }
.kpi-coral { border-top-color: #E11D48; }
.kpi-amber { border-top-color: #D97706; }
.kpi-indigo { border-top-color: #4F46E5; }
.kpi-slate { border-top-color: #334155; }

.kpi-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #334155;
}

.kpi-value {
    font-size: 1.85rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.03em;
    margin: 0.25rem 0 0.15rem 0;
    line-height: 1.1;
}

.kpi-sub {
    font-size: 0.8rem;
    color: #334155;
    line-height: 1.38;
    overflow-wrap: break-word;
}

.kpi-grid-5 {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.85rem;
    align-items: stretch;
    margin-bottom: 0.25rem;
}

.kpi-grid-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    align-items: stretch;
    margin-bottom: 0.25rem;
}

@media (max-width: 1100px) {
    .kpi-grid-5 {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
}

@media (max-width: 720px) {
    .kpi-grid-5,
    .kpi-grid-4 {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

/* Section / Insight Cards */
.surface-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}

.callout-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #4F46E5;
    border-radius: 14px;
    padding: 1.05rem 1.35rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin: 0.9rem 0 1.2rem 0;
}

.callout-title {
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #4F46E5;
    margin-bottom: 0.3rem;
}

.callout-body {
    font-size: 0.96rem;
    color: #0F172A;
    line-height: 1.55;
    margin: 0;
}

/* Onboarding Step Cards — balanced equal-height CSS grid */
.steps-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    align-items: stretch;
}

.checklist-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem 1.2rem;
    font-size: 0.88rem;
    color: #334155;
    line-height: 1.48;
}

@media (max-width: 960px) {
    .steps-grid {
        grid-template-columns: 1fr;
    }
    .checklist-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 600px) {
    .checklist-grid {
        grid-template-columns: 1fr;
    }
}

.step-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.45rem 1.35rem;
    box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
    height: 100%;
    display: flex;
    flex-direction: column;
}

.step-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    border-radius: 10px;
    background: #EEF2FF;
    color: #4F46E5;
    font-weight: 800;
    font-size: 0.9rem;
    margin-bottom: 0.75rem;
}

.step-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.35rem 0;
}

.step-desc {
    font-size: 0.9rem;
    color: #334155;
    line-height: 1.52;
    margin: 0;
}

/* Model Scoreboard Cards */
.model-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.2rem 1.3rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    height: 100%;
}

.model-card-winner {
    border: 2px solid #4F46E5;
    box-shadow: 0 8px 24px rgba(79, 70, 229, 0.12);
    background: linear-gradient(180deg, #FFFFFF 0%, #F5F7FF 100%);
}

.winner-badge {
    display: inline-block;
    background: #4F46E5;
    color: #FFFFFF;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}

.runner-badge {
    display: inline-block;
    background: #F1F5F9;
    color: #475569;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}

.model-name {
    font-size: 1.08rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0 0 0.6rem 0;
}

.model-metric-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.85rem;
    padding: 0.28rem 0;
    border-bottom: 1px solid #F1F5F9;
    color: #334155;
}

.model-metric-row:last-child {
    border-bottom: none;
}

.model-metric-val {
    font-weight: 700;
    color: #0F172A;
}

/* Factor Insight Rows */
.factor-pill-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
}

.factor-pct-badge {
    background: #EEF2FF;
    color: #4338CA;
    font-weight: 800;
    font-size: 0.85rem;
    padding: 0.3rem 0.6rem;
    border-radius: 8px;
    min-width: 64px;
    text-align: center;
    flex-shrink: 0;
}

.factor-name {
    font-size: 0.9rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.15rem 0;
}

.factor-insight {
    font-size: 0.84rem;
    color: #1E293B;
    margin: 0;
    line-height: 1.42;
}

/* Risk Badges */
.risk-badge {
    display: inline-block;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.03em;
}

.risk-low { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.risk-medium { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.risk-high { background: #FFF1F2; color: #BE123C; border: 1px solid #FECDD3; }

/* Confusion Matrix Plain-English Grid */
.cm-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
    margin-top: 0.5rem;
}

.cm-cell {
    border-radius: 14px;
    padding: 1rem 1.05rem;
    border: 1px solid transparent;
}

.cm-good { background: #ECFDF5; border-color: #A7F3D0; }
.cm-warn { background: #FFFBEB; border-color: #FDE68A; }
.cm-bad  { background: #FFF1F2; border-color: #FECDD3; }

.cm-num {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.1;
}

.cm-label {
    font-size: 0.82rem;
    font-weight: 700;
    color: #1E293B;
    margin-top: 0.25rem;
}

.cm-sub {
    font-size: 0.78rem;
    color: #1E293B;
    margin-top: 0.15rem;
    line-height: 1.38;
}

/* Tabs — compact so all 4 tabs stay visible without clipping */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.3rem;
    background: #FFFFFF;
    padding: 0.35rem;
    border-radius: 14px;
    border: 1px solid #CBD5E1;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.5rem 0.78rem;
    font-weight: 600;
    font-size: 0.85rem;
    color: #1E293B;
    border: none;
    height: auto;
    white-space: nowrap;
}

.stTabs [aria-selected="true"] {
    background: #EEF2FF !important;
    color: #3730A3 !important;
    font-weight: 700 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Subtle section heading */
.section-heading {
    font-size: 1.12rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0.3rem 0 0.2rem 0;
}

.section-sub {
    font-size: 0.88rem;
    color: #334155;
    margin: 0 0 0.85rem 0;
}

/* Hide Streamlit footer clutter */
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# UI Helper Functions
# ---------------------------------------------------------------------------

def _esc(value: Any) -> str:
    return html.escape(str(value))


def _pretty_label(col_name: str) -> str:
    """Turn raw column names into readable labels without losing meaning."""
    return col_name.replace("_", " ").strip()


def _kpi_card(label: str, value: str, sub: str, tone: str = "indigo") -> str:
    return (
        f'<div class="kpi-card kpi-{tone}">'
        f'<div class="kpi-label">{_esc(label)}</div>'
        f'<div class="kpi-value">{_esc(value)}</div>'
        f'<div class="kpi-sub">{_esc(sub)}</div>'
        f"</div>"
    )


def _apply_plotly_theme(fig: go.Figure, height: int = 340, legend_bottom: bool = False) -> go.Figure:
    legend_cfg = (
        dict(
            orientation="h",
            yanchor="top",
            y=-0.10,
            xanchor="center",
            x=0.5,
            font=dict(color="#0F172A", size=12),
        )
        if legend_bottom
        else dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(color="#0F172A", size=12),
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=24, r=42, t=58, b=64),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, sans-serif", color="#0F172A", size=13),
        legend=legend_cfg,
        title=dict(
            x=0.01,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(size=15, color="#0F172A", family="Inter, -apple-system, sans-serif"),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(color="#FFFFFF", size=13, family="Inter, -apple-system, sans-serif"),
        ),
        uniformtext=dict(mode="show", minsize=10),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#94A3B8",
        zeroline=False,
        tickfont=dict(color="#0F172A", size=12),
        title_font=dict(color="#0F172A", size=13),
    )
    fig.update_yaxes(
        gridcolor="#E2E8F0",
        linecolor="rgba(0,0,0,0)",
        zeroline=False,
        tickfont=dict(color="#0F172A", size=12),
        title_font=dict(color="#0F172A", size=13),
    )
    # Force high-contrast dark labels on outside bar/scatter text and white bold on inside slices
    for trace in fig.data:
        if trace.type == "bar" and getattr(trace, "textposition", None) == "outside":
            trace.update(
                textfont=dict(color="#0F172A", size=12, family="Inter, -apple-system, sans-serif"),
                cliponaxis=False,
            )
        elif trace.type == "bar" and getattr(trace, "textposition", None) == "inside":
            trace.update(textfont=dict(color="#FFFFFF", size=12, family="Inter, -apple-system, sans-serif"))
        elif trace.type == "scatter" and "text" in (getattr(trace, "mode", "") or ""):
            trace.update(textfont=dict(color="#881337", size=12, family="Inter, -apple-system, sans-serif"))
    return fig


def _fmt_pct(val: float) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val * 100:.1f}%"


def _get_excel_sheets(raw_bytes: bytes) -> list[str]:
    try:
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        names = list(wb.sheetnames)
        wb.close()
        return names
    except Exception:
        return []


def _risk_css_class(tier: str) -> str:
    if tier == "High Risk":
        return "risk-high"
    if tier == "Medium Risk":
        return "risk-medium"
    return "risk-low"


def _compute_outcome_counts(df: pd.DataFrame, target_col: str, positive_label: str) -> tuple[int, int, int, float]:
    y = _encode_target_series(df[target_col], positive_label).dropna()
    total = int(len(y))
    left = int(y.sum())
    stayed = int(total - left)
    rate = (left / total * 100.0) if total > 0 else 0.0
    return total, stayed, left, rate


def _pick_spotlight_column(df: pd.DataFrame, analysis: DatasetAnalysis, target_col: str) -> str | None:
    """Pick an informative categorical column for the Overview snapshot chart."""
    candidates: list[tuple[int, str]] = []
    for col in analysis.categorical_cols:
        if col == target_col:
            continue
        n_uniq = int(df[col].dropna().nunique())
        if 2 <= n_uniq <= 12:
            # Prefer 3-8 groups (like Department, Job Role, Shift, Overtime)
            ideal_score = abs(n_uniq - 5)
            candidates.append((ideal_score, col))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][1]


def _pick_employee_label_col(df: pd.DataFrame, analysis: DatasetAnalysis) -> str | None:
    """Find a friendly ID or name column (if present) purely for display labels."""
    skip_names = [r.name for r in analysis.column_reports if r.status == "Skip"]
    for preferred in ("name", "employee", "emp_id", "id", "email"):
        for col in skip_names:
            if preferred in col.lower():
                return col
    return skip_names[0] if skip_names else None


# ---------------------------------------------------------------------------
# Sidebar Workflow
# ---------------------------------------------------------------------------

def render_sidebar() -> tuple[pd.DataFrame | None, DatasetAnalysis | None, str | None, str | None, str | None]:
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<div class="sidebar-brand-title">📊 Attrition AI Studio</div>'
            '<div class="sidebar-brand-sub">Universal HR Turnover &amp; Risk Predictor</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        # Step 1: Upload
        st.markdown('<div class="sidebar-step">Step 1 · Upload Employee File</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel (.xlsx / .xls)",
            type=["csv", "xlsx", "xls"],
            help="Works with any company's employee table — no special column names needed.",
            label_visibility="collapsed",
        )

        if uploaded_file is None:
            st.info("Upload any CSV or Excel file to get started.")
            st.markdown("---")
            st.caption(
                "Privacy note: Your file stays strictly inside this session. "
                "Personal IDs, names, and emails are automatically excluded from AI training."
            )
            return None, None, None, None, None

        raw_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name
        ext = Path(file_name).suffix.lower()

        sheet_name: str | int = 0
        if ext == ".xlsx":
            sheets = _get_excel_sheets(raw_bytes)
            if len(sheets) > 1:
                sheet_name = st.selectbox("Worksheet", options=sheets, index=0)

        data_key = f"{file_name}|{len(raw_bytes)}|{sheet_name}"
        if st.session_state.get("data_key") != data_key:
            try:
                df_loaded = load_dataset(io.BytesIO(raw_bytes), filename=file_name, sheet_name=sheet_name)
                st.session_state["data_key"] = data_key
                st.session_state["file_name"] = file_name
                st.session_state["raw_df"] = df_loaded
                st.session_state["analysis_init"] = analyze_dataset(df_loaded)
                st.session_state.pop("bundle", None)
                st.session_state.pop("scored_df", None)
                st.session_state.pop("scored_key", None)
                st.session_state.pop("train_config_key", None)
            except Exception as exc:
                st.error(f"Could not open file: {exc}")
                return None, None, None, None, file_name

        df: pd.DataFrame = st.session_state["raw_df"]
        init_analysis: DatasetAnalysis = st.session_state["analysis_init"]
        st.caption(f"Loaded **{file_name}** · {len(df):,} rows × {df.shape[1]} columns")

        # Step 2: Confirm Target Column
        st.markdown('<div class="sidebar-step">Step 2 · Who Stayed or Left?</div>', unsafe_allow_html=True)
        suggested_col = init_analysis.target_suggestions[0].column if init_analysis.target_suggestions else df.columns[-1]
        all_cols = list(df.columns)
        default_col_idx = all_cols.index(suggested_col) if suggested_col in all_cols else 0

        target_col = st.selectbox(
            "Column showing Stayed / Left",
            options=all_cols,
            index=default_col_idx,
            help="Auto-detected based on column name and values. Change it anytime.",
        )

        if init_analysis.target_suggestions and target_col == init_analysis.target_suggestions[0].column:
            st.caption(f"Auto-detected: {init_analysis.target_suggestions[0].reason}")

        target_vals = get_target_values(df, target_col)
        if len(target_vals) < 2:
            st.warning("This column has fewer than 2 unique values. Pick another column.")
            return df, init_analysis, target_col, None, file_name

        guessed_pos = guess_positive_value(target_vals)
        pos_idx = target_vals.index(guessed_pos) if guessed_pos in target_vals else 0
        positive_label = st.selectbox(
            "Which value means 'Employee Left'?",
            options=target_vals,
            index=pos_idx,
            help="All other values in this column are treated as 'Stayed'.",
        )

        if len(target_vals) > 2:
            st.caption(
                f"Note: {len(target_vals)} unique values found. "
                f"'{positive_label}' = Left, all others = Stayed."
            )

        # Re-run profiling for the chosen target (cached per config)
        profile_key = f"{data_key}|{target_col}|{positive_label}"
        if st.session_state.get("profile_key") != profile_key:
            st.session_state["analysis"] = analyze_dataset(df, target_col=target_col, positive_label=positive_label)
            st.session_state["profile_key"] = profile_key
        analysis: DatasetAnalysis = st.session_state["analysis"]

        # Warn gently if user changed target after training
        train_config_base = f"{data_key}|{target_col}|{positive_label}"
        bundle: TrainingBundle | None = st.session_state.get("bundle")
        if bundle is not None and st.session_state.get("train_config_key") != train_config_base:
            st.session_state.pop("bundle", None)
            st.session_state.pop("scored_df", None)
            st.session_state.pop("scored_key", None)
            bundle = None

        # Advanced settings
        leakage_cols = [
            rep.name for rep in analysis.column_reports if rep.status == "Keep" and rep.leakage_warning
        ]
        keep_cols = [rep.name for rep in analysis.column_reports if rep.status == "Keep"]

        with st.expander("Advanced Options", expanded=bool(leakage_cols)):
            use_smote = st.checkbox(
                "Balance unequal groups (SMOTE)",
                value=True,
                help="Helps AI catch leavers when fewer people left than stayed. Applied only to training rows.",
            )
            test_pct = st.slider(
                "Hold-out test size (%)",
                min_value=15,
                max_value=35,
                value=20,
                step=5,
                help="Portion of employees held aside to test AI accuracy honestly.",
            )
            if leakage_cols:
                st.warning(
                    f"⚠️ {len(leakage_cols)} column(s) may reveal the answer after someone leaves. "
                    "Review before training."
                )
            excluded_cols = st.multiselect(
                "Exclude extra columns",
                options=keep_cols,
                default=leakage_cols,
                help="Drop columns you do not want the AI to use (such as exit dates or reasons).",
            )

        # Step 3: Train Button
        st.markdown('<div class="sidebar-step">Step 3 · Run Analysis &amp; AI</div>', unsafe_allow_html=True)
        train_clicked = st.button(
            "🚀 Analyze & Train AI Now",
            type="primary",
            width="stretch",
        )

        if train_clicked:
            progress_bar = st.progress(0.0, text="Starting AutoML pipeline...")
            status_slot = st.empty()

            def _update_progress(pct: float, msg: str) -> None:
                progress_bar.progress(min(max(pct, 0.0), 1.0), text=msg)
                status_slot.caption(msg)

            try:
                new_bundle = train_models(
                    df=df,
                    target_col=target_col,
                    positive_label=positive_label,
                    excluded_cols=excluded_cols,
                    use_smote=use_smote,
                    test_size=test_pct / 100.0,
                    progress_callback=_update_progress,
                )
                st.session_state["bundle"] = new_bundle
                st.session_state["train_config_key"] = train_config_base
                st.session_state.pop("scored_df", None)
                st.session_state.pop("scored_key", None)
                progress_bar.empty()
                status_slot.empty()
                st.success(f"Ready! Winner: **{new_bundle.winner_name}**")
                bundle = new_bundle
            except Exception as exc:
                progress_bar.empty()
                status_slot.empty()
                st.error(f"Training failed: {exc}")

        if bundle is not None:
            st.markdown("---")
            model_bytes = bundle_to_bytes(bundle)
            safe_stem = Path(file_name).stem.replace(" ", "_")
            st.download_button(
                label="💾 Download Trained AI (.joblib)",
                data=model_bytes,
                file_name=f"{safe_stem}_attrition_model.joblib",
                mime="application/octet-stream",
                width="stretch",
            )
            st.caption(
                f"Winner: **{bundle.winner_name}** · Trained {bundle.created_at}"
            )

        return df, analysis, target_col, positive_label, file_name


# ---------------------------------------------------------------------------
# Hero & Welcome Screen
# ---------------------------------------------------------------------------

def render_hero(file_name: str | None, bundle: TrainingBundle | None, df: pd.DataFrame | None) -> None:
    if bundle is not None:
        win_m = bundle.metrics[bundle.winner_name]
        auc_txt = _fmt_pct(win_m.roc_auc) if not np.isnan(win_m.roc_auc) else _fmt_pct(win_m.accuracy)
        pill_label = "AI Ready · Winning Model"
        pill_val = f"{bundle.winner_name} ({auc_txt})"
    elif df is not None and file_name:
        pill_label = "Dataset Loaded"
        pill_val = f"{len(df):,} Employees · Ready to Train"
    else:
        pill_label = "No File Uploaded Yet"
        pill_val = "Drop a CSV or Excel File"

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-content">
                <h1 class="hero-title">Universal Employee Attrition Prediction</h1>
                <p class="hero-subtitle">
                    Upload <strong>any company's</strong> employee CSV or Excel file. The app cleans missing values,
                    skips personal IDs, benchmarks three AI models, explains why people leave in plain English,
                    and runs live <em>What-If</em> retention simulations.
                </p>
            </div>
            <div class="hero-status-pill">
                <div class="hero-status-label">{_esc(pill_label)}</div>
                <div class="hero-status-value">{_esc(pill_val)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="steps-grid">
            <div class="step-card">
                <div class="step-badge">1</div>
                <div class="step-title">Upload Any Employee File</div>
                <p class="step-desc">
                    Use the sidebar to upload a <strong>.csv</strong>, <strong>.xlsx</strong>, or <strong>.xls</strong>
                    file from any HR system. No rigid template or column naming rules required.
                </p>
            </div>
            <div class="step-card">
                <div class="step-badge">2</div>
                <div class="step-title">One-Click AutoML Training</div>
                <p class="step-desc">
                    Confirm the column showing who stayed or left, then click <strong>Analyze &amp; Train AI Now</strong>.
                    Three models (Logistic Regression, Random Forest, XGBoost) compete automatically.
                </p>
            </div>
            <div class="step-card">
                <div class="step-badge">3</div>
                <div class="step-title">Plain-English Insights &amp; What-If</div>
                <p class="step-desc">
                    See top factors linked to leaving, explore every column visually, simulate retention changes
                    in real time, and export a prioritized list of at-risk employees.
                </p>
            </div>
        </div>

        <div style="height: 1.1rem;"></div>

        <div class="surface-card">
            <div class="section-heading">What the Universal Engine Handles Automatically</div>
            <div class="section-sub">Zero coding, zero manual spreadsheet cleanup required.</div>
            <div class="checklist-grid">
                <div>✅ <strong>Any target format:</strong> Yes/No, 1/0, Left/Stayed, True/False, Resigned, Churned</div>
                <div>✅ <strong>Missing values:</strong> Smart median (numbers) &amp; most-frequent (categories)</div>
                <div>✅ <strong>Auto-skip noise:</strong> Unique IDs, names, emails, phones, URLs &amp; constants</div>
                <div>✅ <strong>Leakage guardrails:</strong> Flags hindsight columns like exit dates/reasons</div>
                <div>✅ <strong>Fair class balance:</strong> Safe SMOTE applied only when training rows suffice</div>
                <div>✅ <strong>pandas 2.x &amp; 3.x safe:</strong> Handles modern nullable &amp; string columns cleanly</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 1 — Simple Overview
# ---------------------------------------------------------------------------

def render_tab_overview(
    df: pd.DataFrame,
    analysis: DatasetAnalysis,
    target_col: str,
    positive_label: str,
    bundle: TrainingBundle | None,
) -> None:
    total, stayed, left, rate = _compute_outcome_counts(df, target_col, positive_label)

    # KPI Row — equal-height responsive CSS grid
    if bundle is not None:
        win_m = bundle.metrics[bundle.winner_name]
        auc_display = _fmt_pct(win_m.roc_auc) if not np.isnan(win_m.roc_auc) else "N/A"
        st.markdown(
            '<div class="kpi-grid-5">'
            + _kpi_card("Total Employees", f"{total:,}", f"Rows with valid outcome", "indigo")
            + _kpi_card("Stayed", f"{stayed:,}", f"{100 - rate:.1f}% remained", "teal")
            + _kpi_card("Left", f"{left:,}", f"Marked '{positive_label}'", "coral")
            + _kpi_card("Leaving Rate", f"{rate:.1f}%", f"~1 in {max(1, round(100 / rate)) if rate > 0 else '—'} left", "amber")
            + _kpi_card("Best AI Score", auc_display, f"{bundle.winner_name}", "slate")
            + "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="kpi-grid-4">'
            + _kpi_card("Total Employees", f"{total:,}", "Rows with valid outcome", "indigo")
            + _kpi_card("Stayed", f"{stayed:,}", f"{100 - rate:.1f}% remained", "teal")
            + _kpi_card("Left", f"{left:,}", f"Marked '{positive_label}'", "coral")
            + _kpi_card("Leaving Rate", f"{rate:.1f}%", "Train AI in sidebar", "amber")
            + "</div>",
            unsafe_allow_html=True,
        )

    # Plain-English Executive Summary
    if bundle is not None:
        top3 = ", ".join(f"<strong>{_esc(_pretty_label(f.feature))}</strong> ({f.importance_pct:.0f}%)" for f in bundle.top_factors[:3])
        win_m = bundle.metrics[bundle.winner_name]
        caught_txt = f"{win_m.recall * 100:.0f}%"
        summary_html = (
            f"Out of <strong>{total:,} employees</strong>, <strong>{left:,} ({rate:.1f}%)</strong> left "
            f"and <strong>{stayed:,} ({100 - rate:.1f}%)</strong> stayed. "
            f"Our best AI model (<strong>{_esc(bundle.winner_name)}</strong>) caught <strong>{caught_txt}</strong> of leavers "
            f"in honest hold-out testing. The strongest factors linked to leaving are: {top3}."
        )
        callout_title = "Plain-English Executive Summary"
    else:
        summary_html = (
            f"Out of <strong>{total:,} employees</strong>, <strong>{left:,} ({rate:.1f}%)</strong> are marked as "
            f"<strong>{_esc(positive_label)}</strong> (Left) and <strong>{stayed:,} ({100 - rate:.1f}%)</strong> stayed. "
            f"Click <strong>Analyze &amp; Train AI Now</strong> in the left sidebar to benchmark 3 AI models, "
            f"uncover the top reasons people leave, and unlock live What-If predictions."
        )
        callout_title = "Quick Snapshot · Ready for AI Training"

    st.markdown(
        f'<div class="callout-box">'
        f'<div class="callout-title">{callout_title}</div>'
        f'<p class="callout-body">{summary_html}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Visual Breakdown Row
    left_col, right_col = st.columns([1.0, 1.35])

    with left_col:
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=["Stayed", f"Left ({positive_label})"],
                    values=[stayed, left],
                    hole=0.62,
                    marker=dict(colors=[COLORS["teal"], COLORS["coral"]], line=dict(color="#FFFFFF", width=3)),
                    textinfo="percent",
                    textfont=dict(size=14, color="#FFFFFF", family="Inter, sans-serif"),
                    hovertemplate="<b>%{label}</b><br>Employees: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        fig_donut.add_annotation(
            text=f"<b>{rate:.1f}%</b><br><span style='font-size:12px;color:#334155;'>Left</span>",
            x=0.5,
            y=0.5,
            font=dict(size=24, color="#0F172A"),
            showarrow=False,
        )
        fig_donut.update_layout(title="Who Stayed vs. Left")
        _apply_plotly_theme(fig_donut, height=360, legend_bottom=True)
        st.plotly_chart(fig_donut, width="stretch")

    with right_col:
        spotlight_col = None
        if bundle is not None:
            for f in bundle.top_factors:
                if f.feature in bundle.categorical_cols and 2 <= df[f.feature].dropna().nunique() <= 12:
                    spotlight_col = f.feature
                    break
        if spotlight_col is None:
            spotlight_col = _pick_spotlight_column(df, analysis, target_col)

        if spotlight_col is not None:
            y_bin = _encode_target_series(df[target_col], positive_label)
            cats = _prepare_categorical_series(df[spotlight_col])
            grp = (
                pd.DataFrame({"group": cats, "y": y_bin})
                .dropna()
                .groupby("group", observed=False)["y"]
                .agg(employees="count", left_rate=lambda s: s.mean() * 100.0)
                .reset_index()
                .sort_values("left_rate", ascending=True)
            )
            bar_colors = [
                COLORS["coral"] if r >= rate * 1.25 else (COLORS["amber"] if r >= rate else COLORS["teal"])
                for r in grp["left_rate"]
            ]
            fig_spot = go.Figure(
                go.Bar(
                    x=grp["left_rate"],
                    y=grp["group"],
                    orientation="h",
                    marker=dict(color=bar_colors, cornerradius=6),
                    hovertemplate="<b>%{y}</b><br>Leaving Rate: %{x:.1f}%<extra></extra>",
                )
            )
            # Crisp white-backed annotations so dashed average line never strikes through digits
            for _, row in grp.iterrows():
                fig_spot.add_annotation(
                    x=float(row["left_rate"]),
                    y=row["group"],
                    xanchor="left",
                    xshift=6,
                    text=f"<b>{row['left_rate']:.1f}%</b> ({int(row['employees']):,})",
                    showarrow=False,
                    font=dict(color="#0F172A", size=12, family="Inter, -apple-system, sans-serif"),
                    bgcolor="rgba(255, 255, 255, 0.94)",
                    borderpad=2,
                )
            fig_spot.add_shape(
                type="line",
                x0=rate,
                x1=rate,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                layer="below",
                line=dict(color="#475569", dash="dash", width=2),
            )
            fig_spot.add_annotation(
                x=rate,
                y=1.06,
                xref="x",
                yref="paper",
                text=f"<b>Avg {rate:.1f}%</b>",
                showarrow=False,
                font=dict(color="#0F172A", size=11),
                bgcolor="#F1F5F9",
                bordercolor="#CBD5E1",
                borderwidth=1,
                borderpad=3,
            )
            fig_spot.update_layout(
                title=f"Leaving Rate by {_pretty_label(spotlight_col)}",
                xaxis_title="Leaving Rate (%)",
                xaxis=dict(range=[0, max(grp["left_rate"].max() * 1.48, rate * 1.55, 12)]),
            )
            _apply_plotly_theme(fig_spot, height=360)
            fig_spot.update_layout(margin=dict(l=24, r=48, t=72, b=52))
            st.plotly_chart(fig_spot, width="stretch")
        elif bundle is not None and bundle.top_factors:
            top_slice = bundle.top_factors[:8][::-1]
            fig_top = go.Figure(
                go.Bar(
                    x=[f.importance_pct for f in top_slice],
                    y=[_pretty_label(f.feature) for f in top_slice],
                    orientation="h",
                    marker=dict(color=COLORS["indigo"], cornerradius=6),
                    text=[f"{f.importance_pct:.1f}%" for f in top_slice],
                    textposition="outside",
                )
            )
            fig_top.update_layout(
                title="Top Factors Linked to Leaving",
                xaxis_title="Share of Influence (%)",
                xaxis=dict(range=[0, max((f.importance_pct for f in top_slice), default=10.0) * 1.28]),
            )
            _apply_plotly_theme(fig_top, height=350)
            st.plotly_chart(fig_top, width="stretch")
        else:
            st.info("No categorical column with 2–12 groups found for a snapshot chart. Explore every column in Tab 2.")

    # Data Health Summary
    skipped_count = sum(1 for r in analysis.column_reports if r.status == "Skip")
    leak_count = sum(1 for r in analysis.column_reports if r.status == "Keep" and r.leakage_warning)

    st.markdown('<div class="section-heading">Data Health &amp; Automatic Cleaning</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Summary of what was found and cleaned automatically before AI modeling.</div>',
        unsafe_allow_html=True,
    )
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Columns Analyzed", f"{len(analysis.numeric_cols) + len(analysis.categorical_cols)}", f"{len(analysis.numeric_cols)} numeric · {len(analysis.categorical_cols)} category")
    h2.metric("Missing Cells Fixed", f"{analysis.missing_total:,}", f"{analysis.missing_pct:.1f}% of all cells")
    h3.metric("Columns Auto-Skipped", f"{skipped_count}", "IDs, names, emails, constants")
    h4.metric("Hindsight Warnings", f"{leak_count}", "Flagged in sidebar options")

    with st.expander("View Full Column-by-Column Cleaning Report"):
        rep_rows = [
            {
                "Column": r.name,
                "Type": r.detected_type,
                "Status": r.status,
                "Missing": f"{r.missing_count:,} ({r.missing_pct:.1f}%)",
                "Unique Values": f"{r.unique_count:,}",
                "Plain-English Reason": r.reason,
                "Leakage Note": r.leakage_warning or "—",
            }
            for r in analysis.column_reports
        ]
        st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

    with st.expander("Preview Uploaded Employee Data (first 15 rows)"):
        st.dataframe(df.head(15), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Tab 2 — Why Employees Leave & Explore Every Column
# ---------------------------------------------------------------------------

def render_tab_drivers(
    df: pd.DataFrame,
    analysis: DatasetAnalysis,
    target_col: str,
    positive_label: str,
    bundle: TrainingBundle | None,
) -> None:
    st.markdown('<div class="section-heading">Top Factors Linked to Leaving</div>', unsafe_allow_html=True)
    if bundle is None:
        st.info(
            "Train the AI models in the left sidebar (**Analyze & Train AI Now**) to see the ranked "
            "percentage influence of every factor. In the meantime, you can explore every single column below!"
        )
    else:
        col_sel, col_note = st.columns([1.2, 2.5])
        with col_sel:
            factor_model = st.selectbox(
                "View drivers discovered by:",
                options=list(bundle.factors_by_model.keys()),
                index=list(bundle.factors_by_model.keys()).index(bundle.winner_name),
            )
        with col_note:
            st.caption(
                "All percentages are aggregated from one-hot encoded categories back to the **original column names** "
                "and always add up to **100%**."
            )

        factors = bundle.factors_by_model[factor_model]
        top_n = min(len(factors), 15)
        shown = factors[:top_n][::-1]

        chart_col, insights_col = st.columns([1.3, 1.0])
        with chart_col:
            fig_imp = go.Figure(
                go.Bar(
                    x=[f.importance_pct for f in shown],
                    y=[_pretty_label(f.feature) for f in shown],
                    orientation="h",
                    marker=dict(
                        color=[COLORS["indigo"] if f.feature_type == "Numeric" else COLORS["teal"] for f in shown],
                        cornerradius=6,
                    ),
                    text=[f"{f.importance_pct:.1f}%" for f in shown],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Influence: %{x:.2f}%<extra></extra>",
                )
            )
            max_pct = max((f.importance_pct for f in shown), default=10.0)
            fig_imp.update_layout(
                title=f"Top {top_n} Factors ({factor_model} · Sums to 100%)",
                xaxis_title="Relative Influence (%)",
                xaxis=dict(range=[0, max_pct * 1.28]),
            )
            _apply_plotly_theme(fig_imp, height=max(360, top_n * 30 + 95))
            st.plotly_chart(fig_imp, width="stretch")
            st.caption("Indigo = Numeric column · Teal = Category column")

        with insights_col:
            st.markdown("**Plain-English Takeaways (Top 6)**")
            for f in factors[:6]:
                st.markdown(
                    f"""
                    <div class="factor-pill-card">
                        <div class="factor-pct-badge">{f.importance_pct:.1f}%</div>
                        <div>
                            <div class="factor-name">{_esc(_pretty_label(f.feature))}</div>
                            <p class="factor-insight">{_esc(f.insight)}</p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if len(factors) > top_n:
            with st.expander(f"See all {len(factors)} factors (Total = {sum(f.importance_pct for f in factors):.1f}%)"):
                full_tbl = pd.DataFrame(
                    [
                        {
                            "Column": f.feature,
                            "Type": f.feature_type,
                            "Importance (%)": f.importance_pct,
                            "Pattern": f.insight,
                        }
                        for f in factors
                    ]
                )
                st.dataframe(full_tbl, width="stretch", hide_index=True)

    # Interactive Column Explorer (works for EVERY column, trained or not!)
    st.markdown("---")
    st.markdown('<div class="section-heading">Explore Any Column in Your File</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Select any column below to see how it connects to employees staying or leaving.</div>',
        unsafe_allow_html=True,
    )

    explorable_cols = [c for c in df.columns if c != target_col]
    if not explorable_cols:
        st.info("No extra columns available to explore.")
        return

    default_exp_idx = 0
    if bundle is not None and bundle.top_factors:
        top_feat = bundle.top_factors[0].feature
        if top_feat in explorable_cols:
            default_exp_idx = explorable_cols.index(top_feat)

    sel_col = st.selectbox(
        "Choose a column to explore:",
        options=explorable_cols,
        index=default_exp_idx,
        key="column_explorer_select",
    )

    report = next((r for r in analysis.column_reports if r.name == sel_col), None)
    if report and report.status == "Skip":
        st.warning(f"Note: This column was skipped from AI training — {report.reason}.")

    y_bin = _encode_target_series(df[target_col], positive_label)
    series = df[sel_col]
    valid_mask = y_bin.notna() & series.notna()
    avg_rate = float(y_bin.dropna().mean()) * 100.0 if y_bin.notna().any() else 0.0

    # Summary strip for selected column
    m1, m2, m3, m4 = st.columns(4)
    missing_cnt = int(series.isna().sum())
    m1.metric("Detected Type", report.detected_type if report else "Unknown")
    m2.metric("Missing Values", f"{missing_cnt:,}", f"{missing_cnt / max(len(df), 1) * 100:.1f}%")
    m3.metric("Unique Values", f"{int(series.dropna().nunique()):,}")
    if _is_numeric_series(series) and series.notna().any():
        num_s = _prepare_numeric_series(series).dropna()
        m4.metric("Median (Avg)", f"{num_s.median():,.2f}", f"Range: {num_s.min():,.1f} – {num_s.max():,.1f}")
    elif series.notna().any():
        cats = _prepare_categorical_series(series).dropna()
        top_val = str(cats.value_counts().index[0])
        top_cnt = int(cats.value_counts().iloc[0])
        m4.metric("Most Common", top_val[:20], f"{top_cnt:,} employees")
    else:
        m4.metric("Most Common", "—")

    if valid_mask.sum() < 2:
        st.info("Not enough non-empty rows to draw a chart for this column.")
        return

    if _is_datetime_series(series):
        st.info("This is a date/time column. Showing employee counts by year.")
        years = pd.to_datetime(series[valid_mask], errors="coerce").dt.year.dropna().astype(int)
        if not years.empty:
            y_grp = (
                pd.DataFrame({"year": years, "y": y_bin.loc[years.index]})
                .groupby("year")["y"]
                .agg(count="count", rate=lambda s: s.mean() * 100.0)
                .reset_index()
            )
            fig_dt = go.Figure(go.Bar(x=y_grp["year"].astype(str), y=y_grp["rate"], marker_color=COLORS["indigo"]))
            fig_dt.update_layout(title=f"Leaving Rate by Year ({_pretty_label(sel_col)})", yaxis_title="Leaving Rate (%)")
            _apply_plotly_theme(fig_dt, height=340)
            st.plotly_chart(fig_dt, width="stretch")
        return

    if _is_numeric_series(series):
        num_vals = _prepare_numeric_series(series[valid_mask])
        yv = y_bin.loc[valid_mask]
        stayed_vals = num_vals[yv == 0]
        left_vals = num_vals[yv == 1]

        c_left, c_right = st.columns(2)
        with c_left:
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Histogram(
                    x=stayed_vals,
                    name="Stayed",
                    marker_color=COLORS["teal"],
                    opacity=0.78,
                    nbinsx=25,
                )
            )
            fig_hist.add_trace(
                go.Histogram(
                    x=left_vals,
                    name=f"Left ({positive_label})",
                    marker_color=COLORS["coral"],
                    opacity=0.82,
                    nbinsx=25,
                )
            )
            fig_hist.update_layout(
                barmode="overlay",
                title=f"Distribution of {_pretty_label(sel_col)}",
                xaxis_title=_pretty_label(sel_col),
                yaxis_title="Employees",
            )
            _apply_plotly_theme(fig_hist, height=365)
            st.plotly_chart(fig_hist, width="stretch")

        with c_right:
            if num_vals.nunique() >= 4:
                bins = pd.qcut(num_vals, q=min(6, num_vals.nunique()), duplicates="drop")
                binned = (
                    pd.DataFrame({"range": bins.astype(str), "y": yv})
                    .groupby("range", observed=False, sort=False)["y"]
                    .agg(count="count", left_rate=lambda s: s.mean() * 100.0)
                    .reset_index()
                )
                # Keep original quantile order
                order_map = {str(cat): i for i, cat in enumerate(bins.cat.categories)}
                binned["_ord"] = binned["range"].map(order_map)
                binned = binned.sort_values("_ord")
            else:
                binned = (
                    pd.DataFrame({"range": num_vals.map(_clean_string_value), "y": yv})
                    .groupby("range", observed=False)["y"]
                    .agg(count="count", left_rate=lambda s: s.mean() * 100.0)
                    .reset_index()
                )

            fig_rate = go.Figure()
            fig_rate.add_trace(
                go.Bar(
                    x=binned["range"],
                    y=binned["left_rate"],
                    marker=dict(
                        color=[COLORS["coral"] if r >= avg_rate * 1.2 else (COLORS["amber"] if r >= avg_rate else COLORS["teal"]) for r in binned["left_rate"]],
                        cornerradius=6,
                    ),
                    text=[f"{r:.1f}%" for r in binned["left_rate"]],
                    textposition="outside",
                    customdata=binned["count"],
                    hovertemplate="<b>Range %{x}</b><br>Leaving Rate: %{y:.1f}%<br>Employees: %{customdata:,}<extra></extra>",
                )
            )
            fig_rate.add_shape(
                type="line",
                x0=0,
                x1=1,
                y0=avg_rate,
                y1=avg_rate,
                xref="paper",
                yref="y",
                layer="below",
                line=dict(color="#475569", dash="dash", width=2),
            )
            fig_rate.add_annotation(
                x=1.0,
                y=avg_rate,
                xref="paper",
                yref="y",
                xanchor="right",
                yanchor="bottom",
                text=f"<b>Avg {avg_rate:.1f}%</b>",
                showarrow=False,
                font=dict(color="#0F172A", size=11),
                bgcolor="#F1F5F9",
                bordercolor="#CBD5E1",
                borderwidth=1,
                borderpad=3,
            )
            fig_rate.update_layout(
                title=f"Leaving Rate Across {_pretty_label(sel_col)} Ranges",
                xaxis_title="Value Range",
                yaxis_title="Leaving Rate (%)",
                yaxis=dict(range=[0, max(binned["left_rate"].max() * 1.28, avg_rate * 1.38, 10)]),
            )
            _apply_plotly_theme(fig_rate, height=365)
            st.plotly_chart(fig_rate, width="stretch")

        # Plain-English takeaway
        stayed_med = float(stayed_vals.median()) if len(stayed_vals) else float("nan")
        left_med = float(left_vals.median()) if len(left_vals) else float("nan")
        if not np.isnan(stayed_med) and not np.isnan(left_med):
            diff_word = "higher" if left_med > stayed_med else ("lower" if left_med < stayed_med else "the same")
            st.caption(
                f"Plain-English takeaway: Employees who left had a typical (median) **{_pretty_label(sel_col)}** "
                f"of **{left_med:,.2f}**, which is **{diff_word}** than those who stayed (**{stayed_med:,.2f}**)."
            )
    else:
        cat_vals = _prepare_categorical_series(series[valid_mask])
        yv = y_bin.loc[valid_mask]
        grp = (
            pd.DataFrame({"group": cat_vals, "y": yv})
            .groupby("group", observed=False)["y"]
            .agg(count="count", left_count="sum", left_rate=lambda s: s.mean() * 100.0)
            .reset_index()
        )
        # Keep top 20 groups by headcount if ultra high-cardinality
        if len(grp) > 20:
            grp = grp.sort_values("count", ascending=False).head(20)
            st.caption("Showing the 20 largest groups by employee count.")
        grp = grp.sort_values("left_rate", ascending=False)

        fig_cat = make_subplots(specs=[[{"secondary_y": True}]])
        fig_cat.add_trace(
            go.Bar(
                x=grp["group"],
                y=grp["count"],
                name="Total Employees",
                marker=dict(color="#94A3B8", cornerradius=5),
                opacity=0.65,
                hovertemplate="<b>%{x}</b><br>Total Employees: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_cat.add_trace(
            go.Scatter(
                x=grp["group"],
                y=grp["left_rate"],
                name="Leaving Rate (%)",
                mode="lines+markers+text",
                line=dict(color=COLORS["coral"], width=3),
                marker=dict(size=10, color=COLORS["coral"], line=dict(color="#FFFFFF", width=2)),
                text=[f"{r:.1f}%" for r in grp["left_rate"]],
                textposition="top center",
                hovertemplate="<b>%{x}</b><br>Leaving Rate: %{y:.1f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_cat.update_layout(title=f"Employees & Leaving Rate by {_pretty_label(sel_col)}")
        _apply_plotly_theme(fig_cat, height=395)
        fig_cat.update_yaxes(
            title_text="Employees",
            secondary_y=False,
            gridcolor="#E2E8F0",
            tickfont=dict(color="#0F172A", size=12),
            title_font=dict(color="#0F172A", size=13),
        )
        fig_cat.update_yaxes(
            title_text="Leaving Rate (%)",
            secondary_y=True,
            showgrid=False,
            range=[0, max(grp["left_rate"].max() * 1.32, avg_rate * 1.38, 10)],
            tickfont=dict(color="#9F1239", size=12),
            title_font=dict(color="#9F1239", size=13),
        )
        st.plotly_chart(fig_cat, width="stretch")

        if len(grp) >= 2:
            highest = grp.iloc[0]
            lowest = grp.iloc[-1]
            st.caption(
                f"Plain-English takeaway: **{highest['group']}** has the highest leaving rate "
                f"(**{highest['left_rate']:.1f}%**, {int(highest['left_count'])} of {int(highest['count'])} left), "
                f"compared with **{lowest['group']}** (**{lowest['left_rate']:.1f}%**)."
            )

        with st.expander("View exact group numbers"):
            display_grp = grp.rename(
                columns={
                    "group": sel_col,
                    "count": "Employees",
                    "left_count": "Left Count",
                    "left_rate": "Leaving Rate (%)",
                }
            )
            display_grp["Left Count"] = display_grp["Left Count"].astype(int)
            display_grp["Leaving Rate (%)"] = display_grp["Leaving Rate (%)"].round(1)
            st.dataframe(display_grp, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Tab 3 — AI Model Comparison & Trust Report
# ---------------------------------------------------------------------------

def render_tab_models(bundle: TrainingBundle | None) -> None:
    if bundle is None:
        st.info("Click **Analyze & Train AI Now** in the left sidebar to benchmark Logistic Regression, Random Forest, and XGBoost.")
        return

    st.markdown('<div class="section-heading">3-Model Competition Scoreboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">All three AI models were trained on the same employees and tested honestly on unseen hold-out rows. '
        "The winner is chosen automatically by <strong>ROC-AUC (Ranking Score)</strong>.</div>",
        unsafe_allow_html=True,
    )

    cols = st.columns(len(bundle.metrics))
    ordered_metrics = sorted(
        bundle.metrics.values(),
        key=lambda m: (0 if m.is_winner else 1, -(-1.0 if np.isnan(m.roc_auc) else m.roc_auc)),
    )
    for col_slot, m in zip(cols, ordered_metrics):
        card_cls = "model-card model-card-winner" if m.is_winner else "model-card"
        badge = '<span class="winner-badge">★ Best Model</span>' if m.is_winner else '<span class="runner-badge">Contender</span>'
        col_slot.markdown(
            f"""
            <div class="{card_cls}">
                {badge}
                <div class="model-name">{_esc(m.name)}</div>
                <div class="model-metric-row"><span>Ranking Score (ROC-AUC)</span><span class="model-metric-val">{_fmt_pct(m.roc_auc)}</span></div>
                <div class="model-metric-row"><span>Overall Accuracy</span><span class="model-metric-val">{_fmt_pct(m.accuracy)}</span></div>
                <div class="model-metric-row"><span>Caught Leavers (Recall)</span><span class="model-metric-val">{_fmt_pct(m.recall)}</span></div>
                <div class="model-metric-row"><span>Alert Accuracy (Precision)</span><span class="model-metric-val">{_fmt_pct(m.precision)}</span></div>
                <div class="model-metric-row"><span>Balance Score (F1)</span><span class="model-metric-val">{_fmt_pct(m.f1)}</span></div>
                <div class="model-metric-row"><span>Train Time</span><span class="model-metric-val">{m.training_seconds:.2f}s</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    with st.expander("What do these scores mean in plain English?"):
        st.markdown(
            """
            - **Ranking Score (ROC-AUC):** How well the AI puts real leavers above stayers (50% = coin flip, 100% = perfect).
            - **Caught Leavers (Recall):** Out of everyone who *actually* left, what percentage the AI successfully flagged.
            - **Alert Accuracy (Precision):** Out of everyone the AI flagged as "at risk", what percentage actually left.
            - **Balance Score (F1):** A single combined score balancing catching leavers vs. avoiding false alarms.
            - **Overall Accuracy:** Total percentage of test employees guessed right (can look high even if few people leave, which is why we pick the winner by ROC-AUC).
            """
        )

    # ROC Curve & Interactive Confusion Matrix
    left_c, right_c = st.columns([1.2, 1.0])

    with left_c:
        fig_roc = go.Figure()
        for m in ordered_metrics:
            auc_lbl = f"{m.roc_auc:.3f}" if not np.isnan(m.roc_auc) else "N/A"
            fig_roc.add_trace(
                go.Scatter(
                    x=m.fpr,
                    y=m.tpr,
                    mode="lines",
                    name=f"{m.name} (AUC = {auc_lbl})",
                    line=dict(color=MODEL_COLORS.get(m.name, COLORS["indigo"]), width=3 if m.is_winner else 2),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Guessing (0.50)",
                line=dict(color="#64748B", dash="dash", width=1.5),
            )
        )
        fig_roc.update_layout(
            title="ROC Curve Comparison (Closer to Top-Left is Better)",
            xaxis_title="False Alarm Rate",
            yaxis_title="Caught Leavers Rate",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1.03]),
        )
        _apply_plotly_theme(fig_roc, height=395)
        st.plotly_chart(fig_roc, width="stretch")

    with right_c:
        cm_model_name = st.selectbox(
            "Inspect confusion matrix for:",
            options=[m.name for m in ordered_metrics],
            index=0,
            key="cm_model_select",
        )
        cm_metric: ModelMetrics = bundle.metrics[cm_model_name]
        threshold = st.slider(
            "Risk alert cutoff (%)",
            min_value=10,
            max_value=90,
            value=50,
            step=5,
            help="Lower cutoff catches more leavers (fewer surprises) but raises more false alarms.",
        )
        y_true = np.asarray(cm_metric.y_test)
        y_prob = np.asarray(cm_metric.y_prob_test)
        y_pred = (y_prob >= threshold / 100.0).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        live_rec = recall_score(y_true, y_pred, zero_division=0) * 100.0
        live_prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
        live_f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0

        st.markdown(
            f"""
            <div class="cm-grid">
                <div class="cm-cell cm-good">
                    <div class="cm-num">{tp}</div>
                    <div class="cm-label">✅ Caught Leavers</div>
                    <div class="cm-sub">Correctly flagged as likely to leave.</div>
                </div>
                <div class="cm-cell cm-bad">
                    <div class="cm-num">{fn}</div>
                    <div class="cm-label">⚠️ Missed Leavers</div>
                    <div class="cm-sub">Left, but predicted as staying.</div>
                </div>
                <div class="cm-cell cm-warn">
                    <div class="cm-num">{fp}</div>
                    <div class="cm-label">🔔 False Alarms</div>
                    <div class="cm-sub">Flagged as at-risk, but stayed.</div>
                </div>
                <div class="cm-cell cm-good">
                    <div class="cm-num">{tn}</div>
                    <div class="cm-label">✅ Stayed Correctly</div>
                    <div class="cm-sub">Correctly predicted to stay.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"At **{threshold}%** cutoff: catches **{live_rec:.1f}%** of leavers · "
            f"alert accuracy **{live_prec:.1f}%** · F1 balance **{live_f1:.1f}%**."
        )

    # Grouped Metric Bar Chart
    metric_labels = ["ROC-AUC", "Accuracy", "Recall (Caught)", "Precision", "F1-Score"]
    fig_bar = go.Figure()
    for m in ordered_metrics:
        vals = [
            0.0 if np.isnan(m.roc_auc) else m.roc_auc * 100,
            m.accuracy * 100,
            m.recall * 100,
            m.precision * 100,
            m.f1 * 100,
        ]
        fig_bar.add_trace(
            go.Bar(
                name=m.name,
                x=metric_labels,
                y=vals,
                marker=dict(color=MODEL_COLORS.get(m.name, COLORS["indigo"]), cornerradius=5),
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        )
    fig_bar.update_layout(
        barmode="group",
        title="Side-by-Side Metric Comparison (%)",
        yaxis=dict(range=[0, 118], title="Score (%)"),
    )
    _apply_plotly_theme(fig_bar, height=350)
    st.plotly_chart(fig_bar, width="stretch")

    # Training Transparency Card
    st.markdown('<div class="section-heading">Training Transparency &amp; Fairness Report</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3)
    t1.metric("Training Rows", f"{bundle.train_rows:,}", f"{bundle.train_positive_count:,} left")
    t2.metric("Unseen Test Rows", f"{bundle.test_rows:,}", f"{bundle.test_positive_count:,} left")
    t3.metric("SMOTE Balancing", "Applied" if bundle.smote_applied else "Skipped")
    st.caption(f"**SMOTE note:** {bundle.smote_reason}")
    if bundle.skipped_cols:
        with st.expander(f"View {len(bundle.skipped_cols)} skipped / excluded columns"):
            st.dataframe(
                pd.DataFrame(bundle.skipped_cols, columns=["Column", "Why It Was Excluded"]),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Tab 4 — Real-Time "What-If" Risk Simulator & Retention List
# ---------------------------------------------------------------------------

def render_tab_whatif(df: pd.DataFrame, analysis: DatasetAnalysis, bundle: TrainingBundle | None) -> None:
    if bundle is None:
        st.info("Click **Analyze & Train AI Now** in the left sidebar to unlock the real-time What-If risk simulator and retention list.")
        return

    st.markdown('<div class="section-heading">Real-Time "What-If" Employee Risk Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Adjust any employee detail below to see how leaving risk changes instantly. '
        "You can start from a typical employee or load an actual person from your uploaded file.</div>",
        unsafe_allow_html=True,
    )

    # Setup row: model picker + starting point picker
    ctl1, ctl2, ctl3 = st.columns([1.2, 1.3, 1.6])
    with ctl1:
        sim_model = st.selectbox(
            "Prediction model:",
            options=list(bundle.models.keys()),
            index=list(bundle.models.keys()).index(bundle.winner_name),
            key="sim_model_select",
        )
    with ctl2:
        mode = st.radio(
            "Starting point:",
            options=["Typical employee (average)", "Load existing employee"],
            horizontal=True,
            key="sim_mode",
        )

    base_inputs: dict[str, Any] = dict(bundle.baseline_row)
    preset_id = "baseline"
    baseline_compare_label = "Typical employee"

    if mode == "Load existing employee":
        label_col = _pick_employee_label_col(df, analysis)
        row_labels = [
            f"Row #{i + 1}" + (f" · {_clean_string_value(df.iloc[i][label_col])}" if label_col and pd.notna(df.iloc[i][label_col]) else "")
            for i in range(len(df))
        ]
        with ctl3:
            chosen_idx = st.selectbox(
                "Pick employee to simulate:",
                options=list(range(len(df))),
                format_func=lambda i: row_labels[i],
                key="sim_row_picker",
            )
        preset_id = f"row_{chosen_idx}"
        baseline_compare_label = f"Original ({row_labels[chosen_idx]})"
        row_series = df.iloc[chosen_idx]
        for col in bundle.feature_cols:
            val = row_series[col] if col in row_series.index else np.nan
            if pd.notna(val):
                base_inputs[col] = val

    # Compute baseline probability for side-by-side comparison
    orig_result = predict_employee(bundle, base_inputs, model_name=sim_model, explain_top_k=0)

    # Dynamic Input Form ordered by global importance so key levers appear first!
    ordered_features = [f.feature for f in bundle.factors_by_model.get(sim_model, bundle.top_factors)]
    for col in bundle.feature_cols:
        if col not in ordered_features:
            ordered_features.append(col)

    st.markdown("**Adjust Employee Details (ordered by strongest impact first)**")
    user_inputs: dict[str, Any] = {}
    grid_cols = st.columns(3)

    for idx, col_name in enumerate(ordered_features):
        schema: FeatureSchema = bundle.feature_schemas[col_name]
        w_key = f"whatif_{preset_id}_{col_name}"
        label = _pretty_label(col_name)
        slot = grid_cols[idx % 3]

        with slot:
            if schema.kind == "numeric":
                min_v = float(schema.min_val if schema.min_val is not None else 0.0)
                max_v = float(schema.max_val if schema.max_val is not None else 100.0)
                raw_default = base_inputs.get(col_name, schema.default)
                try:
                    default_f = float(raw_default)
                    if np.isnan(default_f):
                        default_f = float(schema.default)
                except (TypeError, ValueError):
                    default_f = float(schema.default)
                default_f = min(max(default_f, min_v), max_v)
                step = float(schema.step or 1.0)

                if schema.is_int and (max_v - min_v) <= 200:
                    user_inputs[col_name] = st.slider(
                        label,
                        min_value=int(round(min_v)),
                        max_value=int(round(max_v)),
                        value=int(round(default_f)),
                        step=1,
                        key=w_key,
                    )
                elif schema.is_int:
                    user_inputs[col_name] = st.number_input(
                        label,
                        min_value=int(round(min_v)),
                        max_value=int(round(max_v)),
                        value=int(round(default_f)),
                        step=max(1, int(round(step))),
                        key=w_key,
                    )
                else:
                    user_inputs[col_name] = st.number_input(
                        label,
                        min_value=round(min_v, 2),
                        max_value=round(max_v, 2),
                        value=round(default_f, 2),
                        step=round(step, 2) if step >= 0.01 else 0.01,
                        key=w_key,
                    )
            else:
                options = schema.categories or [str(schema.default)]
                raw_default = base_inputs.get(col_name, schema.default)
                default_str = _clean_string_value(raw_default) if pd.notna(raw_default) else str(schema.default)
                if default_str not in options:
                    default_str = options[0]
                user_inputs[col_name] = st.selectbox(
                    label,
                    options=options,
                    index=options.index(default_str),
                    key=w_key,
                )

    # Real-Time Prediction Output
    result = predict_employee(bundle, user_inputs, model_name=sim_model, explain_top_k=6)
    risk_pct = result.probability * 100.0
    delta_pp = (result.probability - orig_result.probability) * 100.0
    tier_color = COLORS["coral"] if result.risk_tier == "High Risk" else (COLORS["amber"] if result.risk_tier == "Medium Risk" else COLORS["teal"])

    res_left, res_right = st.columns([1.05, 1.25])

    with res_left:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=risk_pct,
                number={"suffix": "%", "font": {"size": 42, "color": "#0F172A", "family": "Inter"}},
                delta={
                    "reference": orig_result.probability * 100.0,
                    "suffix": " pts",
                    "increasing": {"color": COLORS["coral"]},
                    "decreasing": {"color": COLORS["teal"]},
                    "font": {"size": 15},
                },
                title={"text": "Estimated Leaving Risk", "font": {"size": 16, "color": "#0F172A"}},
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickwidth": 1.5,
                        "tickcolor": "#334155",
                        "tickfont": {"color": "#0F172A", "size": 12},
                    },
                    "bar": {"color": tier_color, "thickness": 0.28},
                    "bgcolor": "#F1F5F9",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35], "color": "#D1FAE5"},
                        {"range": [35, 65], "color": "#FEF3C7"},
                        {"range": [65, 100], "color": "#FFE4E6"},
                    ],
                },
            )
        )
        _apply_plotly_theme(fig_gauge, height=285)
        st.plotly_chart(fig_gauge, width="stretch")

        badge_cls = _risk_css_class(result.risk_tier)
        delta_note = (
            f"Changed by <strong>{delta_pp:+.1f} pts</strong> vs. {baseline_compare_label} ({orig_result.probability * 100:.1f}%)."
            if abs(delta_pp) >= 0.2
            else f"Same as {baseline_compare_label} ({orig_result.probability * 100:.1f}%)."
        )
        st.markdown(
            f'<div class="surface-card" style="text-align:center;">'
            f'<span class="risk-badge {badge_cls}">{_esc(result.risk_tier)}</span>'
            f'<p style="font-size:0.9rem; color:#0F172A; margin:0.65rem 0 0.25rem 0; line-height:1.48;">{_esc(result.summary)}</p>'
            f'<p style="font-size:0.82rem; color:#334155; margin:0;">{delta_note}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

    with res_right:
        if result.top_drivers:
            d_rev = result.top_drivers[::-1]
            fig_drv = go.Figure(
                go.Bar(
                    x=[d["impact_pp"] for d in d_rev],
                    y=[f"{_pretty_label(d['feature'])} ({d['value']})" for d in d_rev],
                    orientation="h",
                    marker=dict(
                        color=[COLORS["coral"] if d["impact_pp"] > 0 else COLORS["teal"] for d in d_rev],
                        cornerradius=5,
                    ),
                    text=[f"{d['impact_pp']:+.1f} pts" for d in d_rev],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Impact vs. average: %{x:+.1f} percentage points<extra></extra>",
                )
            )
            max_abs = max(abs(d["impact_pp"]) for d in d_rev)
            fig_drv.add_vline(x=0, line_color="#334155", line_width=1.4)
            fig_drv.update_layout(
                title="Why This Employee's Risk Moves Up or Down",
                xaxis_title="Impact on Leaving Risk (percentage points vs. typical employee)",
                xaxis=dict(range=[-max_abs * 1.45, max_abs * 1.45]),
            )
            _apply_plotly_theme(fig_drv, height=350)
            st.plotly_chart(fig_drv, width="stretch")
            st.caption("Coral bars push leaving risk **higher** · Teal bars help keep the employee (**lower risk**).")
        else:
            st.info(
                "All selected values closely match the company's typical employee. "
                "Adjust any slider or dropdown above to see which factors move risk up or down!"
            )

    # Prioritized Retention List (Batch Scoring)
    st.markdown("---")
    st.markdown('<div class="section-heading">At-Risk Employees Retention List</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Every employee in your uploaded file, ranked from highest to lowest predicted leaving risk.</div>',
        unsafe_allow_html=True,
    )

    scored_key = f"{st.session_state.get('train_config_key')}|{sim_model}"
    if st.session_state.get("scored_key") != scored_key:
        st.session_state["scored_df"] = score_dataframe(bundle, df, model_name=sim_model)
        st.session_state["scored_key"] = scored_key
    scored_df: pd.DataFrame = st.session_state["scored_df"]

    f1, f2, f3 = st.columns([1.4, 1.4, 1.0])
    with f1:
        tier_filter = st.multiselect(
            "Filter by Risk Tier:",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
        )
    with f2:
        search_txt = st.text_input("Search any text (name, department, role...):", value="")
    filtered = scored_df[scored_df["Risk_Tier"].isin(tier_filter)] if tier_filter else scored_df.iloc[0:0]
    if search_txt.strip():
        needle = search_txt.strip().lower()
        mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(needle, regex=False)).any(axis=1)
        filtered = filtered[mask]

    # Put risk columns first for instant readability
    front_cols = ["Predicted_Leaving_Risk_%", "Risk_Tier"]
    other_cols = [c for c in filtered.columns if c not in front_cols]
    ordered_df = filtered[front_cols + other_cols]

    with f3:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "⬇️ Export CSV",
            data=ordered_df.to_csv(index=False).encode("utf-8"),
            file_name="at_risk_employees.csv",
            mime="text/csv",
            width="stretch",
        )

    r1, r2, r3 = st.columns(3)
    r1.metric("High Risk (≥65%)", f"{int((scored_df['Risk_Tier'] == 'High Risk').sum()):,}")
    r2.metric("Medium Risk (35–64%)", f"{int((scored_df['Risk_Tier'] == 'Medium Risk').sum()):,}")
    r3.metric("Low Risk (<35%)", f"{int((scored_df['Risk_Tier'] == 'Low Risk').sum()):,}")

    st.dataframe(
        ordered_df.head(500),
        width="stretch",
        hide_index=True,
        column_config={
            "Predicted_Leaving_Risk_%": st.column_config.ProgressColumn(
                "Leaving Risk (%)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
            "Risk_Tier": st.column_config.TextColumn("Risk Tier"),
        },
    )
    if len(ordered_df) > 500:
        st.caption(f"Showing top 500 of {len(ordered_df):,} matching employees. Export CSV to download all rows.")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    df, analysis, target_col, positive_label, file_name = render_sidebar()
    bundle: TrainingBundle | None = st.session_state.get("bundle")

    render_hero(file_name, bundle, df)

    if df is None or analysis is None or not target_col or not positive_label:
        render_welcome()
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📋 Simple Overview",
            "🔍 Why Employees Leave",
            "🤖 AI Model Comparison",
            "🎛️ What-If Risk Simulator",
        ]
    )

    with tab1:
        render_tab_overview(df, analysis, target_col, positive_label, bundle)
    with tab2:
        render_tab_drivers(df, analysis, target_col, positive_label, bundle)
    with tab3:
        render_tab_models(bundle)
    with tab4:
        render_tab_whatif(df, analysis, bundle)


if __name__ == "__main__":
    main()
