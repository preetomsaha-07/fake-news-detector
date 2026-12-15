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
# Custom CSS for professional look (no external assets needed)
# ------------------------------------------------------------------
st.markdown("""
    <style>
    /* Import a clean Google font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    :root {
        --bg-1: #eef2f7;
        --bg-2: #f8fafc;
        --card-bg: rgba(255, 255, 255, 0.85);
        --card-border: rgba(148, 163, 184, 0.28);
        --text-secondary: #475569;
        --accent: #2563eb;
        --accent-2: #7c3aed;
    }

    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, var(--bg-1) 0%, var(--bg-2) 100%);
    }

    /* Hero header */
    .hero {
        background: linear-gradient(120deg, #0f172a 0%, #1e293b 45%, #312e81 100%);
        color: #ffffff;
        border-radius: 18px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 40px rgba(15, 23, 42, 0.25);
        display: flex;
        align-items: center;
        gap: 1.25rem;
    }
    .hero-icon { font-size: 2.5rem; }
    .hero h1 { margin: 0; font-size: 2rem; font-weight: 800; letter-spacing: -0.5px; }
    .hero p { margin: 0.35rem 0 0; color: #cbd5e1; font-size: 1rem; }

    .main-header { font-size: 2rem; font-weight: 700; color: #1e293b; margin-bottom: 0.5rem; letter-spacing: -0.5px; }
    .sub-header { font-size: 1rem; color: var(--text-secondary); margin-bottom: 1.5rem; }

    .result-real .main-header, .main-header.result-real { color: #16a34a; }
    .result-fake .main-header, .main-header.result-fake { color: #dc2626; }
    .result-misleading .main-header, .main-header.result-misleading { color: #d97706; }
    .result-unverified .main-header, .main-header.result-unverified { color: #64748b; }

    /* Score card internals */
    .score-label { font-size: 0.85rem; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.25rem; }
    .score-value { font-size: 2rem; font-weight: 700; margin: 0.25rem 0 0.5rem; }

    /* Glass card */
    .glass-card {
        background: var(--card-bg);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 32px rgba(15, 23, 42, 0.07);
        transition: box-shadow 0.3s ease, transform 0.3s ease;
    }
    .glass-card:hover { box-shadow: 0 14px 44px rgba(15, 23, 42, 0.14); transform: translateY(-2px); }

    /* Recommendation card */
    .rec-card {
        background: var(--card-bg);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--card-border);
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
        box-shadow: 0 8px 32px rgba(15, 23, 42, 0.07);
    }
    .rec-card.rec-real { border-left: 4px solid #16a34a; }
    .rec-card.rec-fake { border-left: 4px solid #dc2626; }
    .rec-card.rec-misleading { border-left: 4px solid #d97706; }
    .rec-card.rec-unverified { border-left: 4px solid #64748b; }

    /* Badges */
    .badge {
        display: inline-block;
        padding: 0.3rem 1rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #ffffff;
        vertical-align: middle;
    }
    .badge-real { background: linear-gradient(135deg, #22c55e, #15803d); }
    .badge-fake { background: linear-gradient(135deg, #ef4444, #b91c1c); }
    .badge-misleading { background: linear-gradient(135deg, #f59e0b, #b45309); }
    .badge-unverified { background: linear-gradient(135deg, #64748b, #334155); }

    /* Score meter styling */
    .meter-container {
        position: relative;
        height: 30px;
        border-radius: 15px;
        background: #e2e8f0;
        overflow: hidden;
        margin: 8px 0;
    }

    .meter-fill {
        height: 100%;
        border-radius: 15px;
        transition: width 0.6s ease, background 0.6s ease;
    }

    .meter-label {
        position: absolute;
        width: 100%;
        text-align: center;
        line-height: 30px;
        font-weight: 500;
        color: white;
    }

    /* Color themes per score */
    .low { background: #f87171; }
    .medium { background: #f6ad55; }
    .high { background: #84cc16; }

    /* Streamlit widget polish */
    .stTextArea textarea, .stTextInput input { border-radius: 12px; border: 1px solid #cbd5e1; }
    .stButton > button { border-radius: 12px; }
    .stButton > button[kind="primary"], .stButton > button[data-broadcast="primary"] {
        background: linear-gradient(135deg, var(--accent), var(--accent-2));
        color: #ffffff;
        border: none;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
    }
    .stButton > button[kind="primary"]:hover { filter: brightness(1.08); }
    .stExpander details > summary { font-weight: 600; }
    .stAlert { border-radius: 14px; }

    /* Hide Streamlit menu/footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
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
            "axis": {"range": [min_val, max_val]},
            "bar": {"color": color},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "gray",
        },
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------
# Main app
# ------------------------------------------------------------------
def main():
    st.markdown("""
        <div class="hero">
            <div class="hero-icon">📰</div>
            <div>
                <h1>IBM Fake News Detector</h1>
                <p>AI-Powered News Authentication using IBM watsonx Granite + Watsonx Orchestrate</p>
            </div>
        </div>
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
                        color_continuous_scale=["#e2e8f0", "#84cc16"],
                        range_color=[0, 100],
                    )
                    fig.update_layout(height=300, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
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