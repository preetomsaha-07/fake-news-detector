"""
app.py — Professional Streamlit Dashboard for Fake News Detector.

Features:
- Input: headline or full article text, or paste a URL
- Analysis: IBM Granite classification (Real/Fake/Misleading/Unverified)
- Scores: Trust, Risk, Authenticity, Confidence
- Category: Politics, Health, Finance, Technology, Sports
- Watsonx Orchestrate Fact Verification Agent — explains WHY
- AI Explanation Section
- Risk Meter, Trust Score Meter visualizations
- Recommendation before sharing
- Clean UI with professional styling
"""

import streamlit as st
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
from bs4 import BeautifulSoup
from datetime import datetime

# --- Page config must be the very first Streamlit command ---
st.set_page_config(
    page_title="IBM Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Custom CSS for professional look (matching SecureVault enterprise UI)
# ------------------------------------------------------------------
st.markdown("""
    <style>
    /* Import clean Google fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-main: #030712;
        --card-bg: rgba(15, 23, 42, 0.8);
        --card-border: #1e293b;
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --accent-blue: #0ea5e9;
        --accent-cyan: #22d3ee;
        --accent-gradient: linear-gradient(135deg, #0ea5e9 0%, #2563eb 100%);
        --glass-bg: rgba(15, 23, 42, 0.6);
        --glass-border: rgba(255, 255, 255, 0.1);
    }

    .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: var(--bg-main) !important;
        color: var(--text-primary);
    }

    /* Hide default Streamlit elements */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    /* --- Top Status Ticker Bar --- */
    .top-ticker {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #030712;
        border-bottom: 1px solid #1e293b;
        padding: 0.4rem 1.5rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #94a3b8;
        margin: -4rem -4rem 1rem -4rem;
    }
    .top-ticker-left {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-weight: 500;
    }
    .top-ticker-right {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .status-badge {
        background-color: #38bdf8;
        color: #f8fafc;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.7rem;
        letter-spacing: 0.5px;
    }

    /* --- Top Navigation Header --- */
    .nav-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.75rem 0;
        margin-bottom: 2rem;
        border-bottom: 1px solid #1e293b;
    }
    .nav-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .brand-icon {
        width: 38px;
        height: 38px;
        background: #1e293b;
        color: #38bdf8;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        font-weight: 700;
        border: 1px solid #334155;
    }
    .brand-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.5px;
        line-height: 1.1;
    }
    .brand-title span { color: #38bdf8; }
    .brand-subtitle {
        font-size: 0.75rem;
        color: #94a3b8;
    }
    .pill-enterprise {
        background: #082f49;
        color: #7dd3fc;
        font-size: 0.65rem;
        font-weight: 700;
        padding: 0.15rem 0.45rem;
        border-radius: 4px;
        border: 1px solid #0c4a6e;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .nav-links {
        display: flex;
        align-items: center;
        gap: 1.5rem;
        font-size: 0.88rem;
        font-weight: 600;
        color: #94a3b8;
    }
    .nav-btn-primary {
        background: var(--accent-gradient);
        color: #ffffff !important;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.85rem;
        text-decoration: none;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.3);
    }

    /* --- Hero Section --- */
    .hero-container {
        text-align: center;
        max-width: 850px;
        margin: 2rem auto 3rem auto;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(14, 165, 233, 0.1);
        border: 1px solid rgba(125, 211, 252, 0.3);
        color: #38bdf8;
        padding: 0.35rem 1rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 1.25rem;
    }
    .hero-title-main {
        font-size: 3.1rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
        letter-spacing: -1.2px;
        margin-bottom: 1rem;
    }
    .hero-title-gradient {
        background: linear-gradient(135deg, #38bdf8 0%, #0284c7 50%, #2563eb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-desc {
        font-size: 1.05rem;
        color: #94a3b8;
        line-height: 1.6;
        max-width: 680px;
        margin: 0 auto 2rem auto;
    }
    .hero-actions {
        display: flex;
        justify-content: center;
        gap: 1rem;
    }
    .btn-hero-primary {
        background: var(--accent-gradient);
        color: #ffffff;
        font-weight: 700;
        font-size: 0.92rem;
        padding: 0.75rem 1.75rem;
        border-radius: 10px;
        border: none;
        box-shadow: 0 6px 20px rgba(2, 132, 199, 0.35);
        cursor: pointer;
    }
    .btn-hero-secondary {
        background: #0f172a;
        color: #f8fafc;
        font-weight: 700;
        font-size: 0.92rem;
        padding: 0.75rem 1.75rem;
        border-radius: 10px;
        border: 1px solid #334155;
        box-shadow: 0 2px 5px rgba(0,0,0,0.04);
    }

    /* Main Header / Sub Header */
    .main-header {
        font-size: 1.75rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .sub-header {
        font-size: 0.88rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }

    /* --- Browser Mockup Window --- */
    .mockup-window {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 14px;
        box-shadow: 0 20px 50px rgba(15, 23, 42, 0.2);
        overflow: hidden;
        margin-bottom: 3rem;
    }
    .mockup-header {
        background: #0f172a;
        border-bottom: 1px solid #1e293b;
        padding: 0.6rem 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .mockup-dots {
        display: flex;
        gap: 0.4rem;
    }
    .dot { width: 10px; height: 10px; border-radius: 50%; }
    .dot-red { background: #ef4444; }
    .dot-yellow { background: #f59e0b; }
    .dot-green { background: #22c55e; }
    .mockup-url {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 6px;
        padding: 0.25rem 1.25rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #94a3b8;
        width: 50%;
        text-align: center;
    }
    .mockup-status {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: #38bdf8;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .mockup-body {
        padding: 1.75rem;
        background: var(--bg-main);
    }

    /* --- Cards inside mockup --- */
    .glass-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        color: var(--text-primary);
    }
    .score-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .score-value {
        font-size: 2rem;
        font-weight: 800;
        margin: 0.2rem 0;
    }

    /* Badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.85rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #ffffff;
    }
    .badge-real { background: #16a34a; }
    .badge-fake { background: #dc2626; }
    .badge-misleading { background: #d97706; }
    .badge-unverified { background: #475569; }

    /* Rec Cards */
    .rec-card {
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
        background: #1e293b;
        border: 1px solid #334155;
        color: var(--text-primary);
    }
    .rec-card.rec-real { border-left: 4px solid #16a34a; }
    .rec-card.rec-fake { border-left: 4px solid #dc2626; }
    .rec-card.rec-misleading { border-left: 4px solid #d97706; }
    .rec-card.rec-unverified { border-left: 4px solid #64748b; }

    /* Streamlit Form Polish */
    .stTextArea textarea, .stTextInput input {
        border-radius: 10px !important;
        border: 1px solid #334155 !important;
        background-color: #0f172a !important;
        color: var(--text-primary) !important;
    }
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 700 !important;
    }
    .stButton > button[kind="primary"], .stButton > button[data-broadcast="primary"] {
        background: var(--accent-gradient) !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.35) !important;
    }

    /* Mockup body Streamlit integration */
    .mockup-body .element-container {
        margin-bottom: 1rem;
    }
    .mockup-body .stMarkdown {
        margin-bottom: 0.5rem;
    }
    .mockup-body .stTextArea > div > div {
        background: transparent;
    }
    .mockup-body .stFileUploader {
        background: #0f172a;
        border: 2px dashed #334155;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .mockup-body .stFileUploader:hover {
        border-color: #0284c7;
        background: #1e293b;
    }
    .mockup-body .stFileUploader label {
        color: var(--text-secondary) !important;
        font-weight: 600 !important;
    }
    .mockup-body .stFileUploader small {
        color: var(--text-secondary) !important;
    }

    /* Expanders dark theme */
    .stExpander {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
    }
    .stExpander summary {
        color: var(--text-primary) !important;
    }
    .stExpander > div > div {
        background: transparent !important;
    }

    /* Dataframe dark theme */
    .stDataFrame {
        background: #1e293b !important;
    }

    /* Download button dark theme */
    .stDownloadButton > button {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        color: var(--text-primary) !important;
    }
    .stDownloadButton > button:hover {
        border-color: #0284c7 !important;
    }

    /* Divider */
    hr {
        border-color: #1e293b !important;
    }

    /* Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #030712 0%, #0f172a 100%);
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #38bdf8 !important;
    }
    section[data-testid="stSidebar"] .stCheckbox label,
    section[data-testid="stSidebar"] .stTextInput label {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] input {
        background: #0f172a !important;
        border: 1px solid #334155 !important;
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: var(--accent-gradient) !important;
        color: #ffffff !important;
        border: none !important;
    }
    section[data-testid="stSidebar"] .stSelectbox > div > div {
        background: #0f172a !important;
        border: 1px solid #334155 !important;
    }
    section[data-testid="stSidebar"] .stNumberInput input {
        background: #0f172a !important;
        border: 1px solid #334155 !important;
        color: #e2e8f0 !important;
    }
    </style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Import our backend modules (they live in the same repo)
# ------------------------------------------------------------------
from utils import sanitize_input, generate_summary, format_timestamp
from backend import FakeNewsAnalysisBackend, get_backend

from ibm_cloud_service import IBMCloudService
from orchestrate_service import OrchestrateService


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_article_from_url(url: str) -> str:
    """Download a news article from a URL and extract its text (title + paragraphs)."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) FakeNewsDetector/1.0"
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    title = soup.title.get_text(strip=True) if soup.title else ""

    # Extract readable paragraph text, skipping scripts/styles/nav
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    body = " ".join(p for p in paragraphs if len(p) > 40)

    text = f"{title}. {body}" if title else body
    if not text or len(text) < 50:
        raise ValueError("Could not extract readable article text from that URL.")
    return text[:8000]  # cap to keep Granite prompt manageable


# ------------------------------------------------------------------
# Helper: render a circular/bar-style meter using Plotly (works in Streamlit)
# ------------------------------------------------------------------
def render_meter(label: str, score: float, min_val: int = 0, max_val: int = 100,
                 colors: dict | None = None) -> None:
    """Render a horizontal score meter with Plotly."""
    colors = colors or {
        "low": "#f87171",    # red-500
        "medium": "#f6ad55", # amber-500
        "high": "#84cc16",   # green-500
    }
    # Determine color band
    if score <= 40:
        band = "low"
    elif score <= 70:
        band = "medium"
    else:
        band = "high"

    color = colors[band]
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = score,
        domain = {"x": [0, 1], "y": [0, 1]},
        title = {"text": label, "font": {"size": 20}},
        gauge = {
            "axis": {"range": [min_val, max_val], "tickcolor": "#94a3b8"},
            "bar": {"color": color},
            "bgcolor": "#0f172a",
            "borderwidth": 1,
            "bordercolor": "#334155",
        },
    ))
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"}
    )
    fig.update_traces(
        gauge_axis_tickfont_color="#94a3b8",
        number_font_color="#f8fafc"
    )
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------
# Main app
# ------------------------------------------------------------------
def main():
    # --- Top Status Ticker Bar ---
    st.markdown("""
        <div class="top-ticker">
            <div class="top-ticker-left">
                🟢 IBM WATSONX LEDGER SYNCHRONIZED &nbsp;|&nbsp; Block #1024 verified 3s ago
            </div>
            <div class="top-ticker-right">
                ✓ 0 Model Anomalies Detected &nbsp;|&nbsp; <span class="status-badge">NODE NOMINAL</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # --- Top Navigation Header ---
    st.markdown("""
        <div class="nav-bar">
            <div class="nav-brand">
                <div class="brand-icon">🛡️</div>
                <div>
                    <div class="brand-title">FAKE<span>VAULT</span> <span class="pill-enterprise">Enterprise</span></div>
                    <div class="brand-subtitle">Digital Truth & Verification Platform</div>
                </div>
            </div>
            <div class="nav-links">
                <div>Overview</div>
                <div>Analysis</div>
                <div>Evidence Chain</div>
                <div>Fact Lab</div>
                <a href="#" class="nav-btn-primary">OPEN PLATFORM ➔</a>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # --- Hero Section ---
    st.markdown("""
        <div class="hero-container">
            <div class="hero-pill">🛡️ IBM watsonx & Granite AI Platform ✨</div>
            <h1 class="hero-title-main">
                Authenticate Every News.<br>
                <span class="hero-title-gradient">Preserve Truth in Media.</span>
            </h1>
            <p class="hero-desc">
                FakeVault brings advanced AI classification, IBM watsonx Granite analysis,
                and Watsonx Orchestrate fact verification into one high-assurance intelligence platform.
            </p>
            <div class="hero-actions">
                <button class="btn-hero-primary">EXPLORE DASHBOARD ➔</button>
                <button class="btn-hero-secondary">⚡ RUN VERIFICATION AGENT</button>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # --- Browser Mockup Window (opens) ---
    st.markdown("""
        <div class="mockup-window">
            <div class="mockup-header">
                <div class="mockup-dots">
                    <div class="dot dot-red"></div>
                    <div class="dot dot-yellow"></div>
                    <div class="dot dot-green"></div>
                </div>
                <div class="mockup-url">🔒 https://fakevault.ibm.com/app/analysis/live-0142</div>
                <div class="mockup-status">
                    <span>256-BIT TLS ENCRYPTED</span> | <span style="color:#22c55e">🟢 SECURE</span>
                </div>
            </div>
            <div class="mockup-body">
    """, unsafe_allow_html=True)

    # Initialize backend (singleton across reruns) — gracefully handle missing/invalid creds
    try:
        backend = get_backend()
    except Exception as e:
        st.error(
            "IBM Cloud credentials not configured. Please:\n"
            "1. Create a .env file with your IBM API Key, Project ID, and URL\n"
            "2. Run `py -m pip install -r requirements.txt --break-system-packages`\n"
            f"3. See README.md for setup details.\n"
            f"Error: {e}"
        )
        st.stop()

    if not backend.watsonx.is_available():
        st.error(
            "IBM watsonx is not initialized. On Streamlit Cloud, add "
            "IBM_API_KEY and IBM_PROJECT_ID under Manage app → Settings → Secrets, "
            "then reboot the app. Locally, set them in your .env file."
        )
        st.stop()

    # ------------------------------------------------------------------
    # Sidebar controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Settings")
        run_verification = st.checkbox(
            "Run Watsonx Orchestrate Fact Verification Agent",
            value=True,
            help="Explains WHY the news is likely fake (not just the label)"
        )
        show_category = st.checkbox("Show Category Detection", value=True)
        show_trust_scores = st.checkbox("Show Trust/Risk Scores", value=True)
        st.divider()
        st.header("🔗 URL Input")
        url_input = st.text_input(
            "Paste a news article URL",
            placeholder="https://example.com/news-article",
            help="Enter a full URL to a news article; the system will fetch and analyze it"
        )
        st.divider()
        st.header("ℹ️ About")
        st.markdown("""
        **Project**: Fake News Detector using IBM watsonx Granite and Watsonx Orchestrate
        **Tech Stack**: IBM watsonx.ai, Granite Foundation Model, Watsonx Orchestrate, Streamlit
        **Authors**: Preetom Saha
        """)

    # ------------------------------------------------------------------
    # Main input area
    # ------------------------------------------------------------------
    col1, col2 = st.columns([3, 1])

    with col1:
        st.markdown('<p class="sub-header">Enter news content to analyze</p>', unsafe_allow_html=True)
        user_input = st.text_area(
            "News headline or article text",
            placeholder="Paste a news headline or paste the full article text here...",
            height=120,
            label_visibility="collapsed",
        )

        uploaded_file = st.file_uploader(
            "Or upload a .txt file",
            type=["txt"],
            help="Upload a text file containing the news article",
        )

        # Resolve the text from input or uploaded file
        if uploaded_file is not None:
            raw_text = uploaded_file.read().decode("utf-8", errors="replace")
        elif user_input:
            raw_text = user_input
        elif url_input:
            with st.spinner("🌐 Fetching article from URL..."):
                try:
                    raw_text = fetch_article_from_url(url_input)
                except Exception as exc:
                    st.error(f"Could not fetch article from URL: {exc}")
                    raw_text = None
        else:
            raw_text = None

    with col2:
        st.markdown("**Quick test:**")
        if st.button("▶️ Analyze", type="primary", use_container_width=True):
            if not raw_text:
                st.error("Please enter news text or upload a file first.")
            else:
                st.session_state["run_analysis"] = True
                st.session_state["analysis_text"] = raw_text
        else:
            st.session_state.pop("run_analysis", None)

    # ------------------------------------------------------------------
    # Trigger analysis
    # ------------------------------------------------------------------
    if st.session_state.get("run_analysis") and "analysis_text" in st.session_state:
        raw_text = st.session_state["analysis_text"]
        with st.spinner("🔍 Analyzing with IBM watsonx Granite..."):
            report = backend.analyze_news(
                raw_text,
                run_fact_verification=run_verification,
            )

        # ------------------------------------------------------------------
        # Render results
        # ------------------------------------------------------------------
        label = report.get("classification", {}).get("label", "Unverified News")
        scores = report.get("scores", {})
        classification = report.get("classification", {})
        fact_verif = report.get("fact_verification", {})
        category = report.get("category", "Other")
        category_conf = report.get("category_confidence", {})

        # Determine meter colors based on label
        if label == "Real News":
            trust_color = "#84cc16"  # green
            risk_color = "#68d391"
        elif label == "Fake News":
            trust_color = "#f87171"  # red
            risk_color = "#f87171"
        elif label == "Misleading News":
            trust_color = "#f6ad55"  # amber
            risk_color = "#f6ad55"
        else:  # Unverified
            trust_color = "#e2e8f0"  # gray
            risk_color = "#cbd5e1"

        # Header with label and badge
        badge_map = {
            "Real News": ("badge-real", "Real News"),
            "Fake News": ("badge-fake", "Fake News"),
            "Misleading News": ("badge-misleading", "Misleading News"),
            "Unverified News": ("badge-unverified", "Unverified News"),
        }
        badge_class, badge_text = badge_map.get(label, ("badge-unverified", label))
        st.markdown(f'<p class="main-header">{label} <span class="badge {badge_class}">{badge_text}</span></p>', unsafe_allow_html=True)

        # ---- Key Scores Row ----
        c1, c2, c3, c4 = st.columns(4)

        score_cards = [
            ("Trust Score", scores.get("trust_score", 0), trust_color),
            ("Risk Score", scores.get("risk_score", 0), risk_color),
            ("Confidence", scores.get("confidence_score", 0), "#475569"),
            ("Authenticity Score", scores.get("authenticity_score", 0), trust_color),
        ]
        for (col, (label, value, color)) in zip((c1, c2, c3, c4), score_cards):
            with col:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown(f'<div class="score-label">{label}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="score-value" style="color:{color}">{value:.0f}/100</div>', unsafe_allow_html=True)
                if label in ("Trust Score", "Risk Score"):
                    meter_colors = {"low": "#f87171", "medium": "#f6ad55", "high": "#84cc16"} if label == "Trust Score" else {"low": "#84cc16", "medium": "#f6ad55", "high": "#f87171"}
                    render_meter(label, value, colors=meter_colors)
                st.markdown('</div>', unsafe_allow_html=True)

        # ---- Category Detection ----
        if show_category:
            with st.expander("📂 News Category Detection", expanded=False):
                if category_conf:
                    cat_df = pd.DataFrame(
                        list(category_conf.items()),
                        columns=["Category", "Confidence (%)"]
                    )
                    fig = px.bar(
                        cat_df,
                        x="Category",
                        y="Confidence (%)",
                        color="Confidence (%)",
                        color_continuous_scale=["#1e293b", "#22d3ee"],
                        range_color=[0, 100],
                    )
                    fig.update_layout(
                        height=300,
                        showlegend=False,
                        margin=dict(l=0, r=0, t=10, b=0),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "#f8fafc"},
                        xaxis={"tickfont": {"color": "#94a3b8"}, "gridcolor": "#334155"},
                        yaxis={"tickfont": {"color": "#94a3b8"}, "gridcolor": "#334155"},
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown(f"**Detected Category:** `{category}`")
                if category_conf.get("Other", 0) == max(category_conf.values(), default=0):
                    st.caption("Low confidence — article may span multiple topics or be uncategorized.")

        # ---- Classification Detail ----
        with st.expander("🔍 Classification Details", expanded=True):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**Label:** {label}")
                st.markdown(f"**Confidence Score:** {classification.get('confidence_score', 0)}/100")
                st.markdown(f"**Authenticity Score:** {classification.get('authenticity_score', 0)}/100")
            with col_b:
                st.markdown(f"**Explanation:**")
                st.caption(classification.get("explanation", "No explanation available"))
                st.markdown(f"**Key Suspicious Claims:**")
                claims = classification.get("key_suspicious_claims", [])
                if claims:
                    for claim in claims:
                        st.markdown(f"• {claim}")
                else:
                    st.markdown("• No suspicious claims detected")
                st.markdown(f"**Fact Check Summary:**")
                st.caption(classification.get("fact_check_summary", "No summary available"))

        # ---- Recommendation Banner ----
        recommendation = classification.get("recommendation", "Share with caution")
        rec_class_map = {
            "Real News": "rec-real",
            "Fake News": "rec-fake",
            "Misleading News": "rec-misleading",
            "Unverified News": "rec-unverified",
        }
        rec_class = rec_class_map.get(label, "rec-unverified")
        st.markdown(f"""
        <div class="rec-card {rec_class}">
            <strong>💡 Recommendation:</strong> {recommendation}
        </div>
        """, unsafe_allow_html=True)

        # ---- Watsonx Orchestrate Fact Verification Agent ----
        if run_verification and fact_verif.get("enabled"):
            st.markdown("### 🤖 Watsonx Orchestrate Fact Verification Agent")
            st.caption("Understanding WHY this news is classified this way...")

            why_fake = fact_verif.get("why_fake")
            key_findings = fact_verif.get("key_findings", [])
            logical_fallacies = fact_verif.get("logical_fallacies", [])
            verification_steps = fact_verif.get("verification_steps", [])
            confidence_adj = fact_verif.get("confidence_adjustment", 0)

            if why_fake:
                st.info(why_fake)
            else:
                st.caption("Orchestrate explanation unavailable — showing pattern-based analysis instead.")

            # Key findings
            if key_findings:
                st.markdown("**Detected Misinformation Patterns:**")
                for finding in key_findings:
                    st.markdown(f"• {finding}")

            # Logical fallacies
            if logical_fallacies:
                st.markdown("**Logical Fallacies Detected:**")
                for fallacy in logical_fallacies:
                    st.markdown(f"• {fallacy}")

            # Verification steps
            if verification_steps:
                st.markdown("**Recommended Verification Steps:**")
                for i, step in enumerate(verification_steps, 1):
                    st.markdown(f"{i}. {step}")

            # Confidence adjustment note
            if confidence_adj != 0:
                adj_label = "reduced" if confidence_adj < 0 else "increased"
                st.warning(f"Trust score {adj_label} by {abs(confidence_adj):.0f} points due to misinformation patterns detected.")

        # ---- Download / Copy Report ----
        st.divider()
        st.markdown("### 📥 Export Report")
        report_json = json.dumps(report, indent=2, ensure_ascii=False)
        st.download_button(
            label="Download full report (JSON)",
            data=report_json,
            file_name=f"fake_news_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )

        # Reset analysis flag
        st.session_state.pop("run_analysis", None)

    # ------------------------------------------------------------------
    # Close mockup-body and mockup-window
    # ------------------------------------------------------------------
    st.markdown("""
            </div>
        </div>
    """, unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Footer / disclaimer
    # ------------------------------------------------------------------
    st.divider()
    st.caption("""
    ⚠️ **Disclaimer**: This tool uses AI classification and should not be the sole basis
    for decisions. Always verify important news from multiple trusted sources before sharing.
    IBM watsonx Granite + Watsonx Orchestrate | Built for IBM SkillsBuild AICTE Internship
    """)


# ------------------------------------------------------------------
# Run the app
# ------------------------------------------------------------------
if __name__ == "__main__":
    main()