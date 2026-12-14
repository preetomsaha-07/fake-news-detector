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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wghttl@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Main header styling */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }

    .sub-header {
        font-size: 1rem;
        color: #64748b;
        margin-bottom: 2rem;
    }

    /* Card-like container */
    .card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        border: 1px solid #e2e8f0;
    }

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
    .low { background: #f87171; }    /* ~0-40 */
    .medium { background: #f6ad55; }  /* ~41-70 */
    .high { background: #84cc16; }    /* ~71-100 */

    /* Tab icons */
    .nav-icon { font-size: 1.2rem; }

    /* Result card */
    .result-positive { border-left: 4px solid #84cc16; }
    .result-negative { border-left: 4px solid #f87171; }
    .result-neutral { border-left: 4px solid #e2e8f0; }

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
    st.title("📰 IBM Fake News Detector")
    st.caption("AI-Powered News Authentication using IBM watsonx Granite + Watsonx Orchestrate")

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
        **Authors**: IBM SkillsBuild AICTE Internship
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

        # Header with label
        label_color_map = {
            "Real News": "#22c55e",
            "Fake News": "#f87171",
            "Misleading News": "#f6ad55",
            "Unverified News": "#e2e8f0",
        }
        st.markdown(f'<p class="main-header" style="color:{label_color_map.get(label, "#1e293b")}">'
                    f"{label}</p>", unsafe_allow_html=True)

        # ---- Key Scores Row ----
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Trust Score**")
            st.markdown(f'<div style="font-size:2rem; font-weight:700; color:{trust_color}">{scores.get("trust_score", 0):.0f}/100</div>',
                        unsafe_allow_html=True)
            render_meter("Trust", scores.get("trust_score", 0), colors={"low": "#f87171", "medium": "#f6ad55", "high": "#84cc16"})
            st.markdown('</div>', unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Risk Score**")
            st.markdown(f'<div style="font-size:2rem; font-weight:700; color:{risk_color}">{scores.get("risk_score", 0):.0f}/100</div>',
                        unsafe_allow_html=True)
            render_meter("Risk", scores.get("risk_score", 0), colors={"low": "#84cc16", "medium": "#f6ad55", "high": "#f87171"})
            st.markdown('</div>', unsafe_allow_html=True)

        with c3:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Confidence**")
            st.markdown(f'<div style="font-size:1.2rem; color:#64748b">{scores.get("confidence_score", 0):.0f}/100</div>',
                        unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c4:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Authenticity Score**")
            st.markdown(f'<div style="font-size:2rem; font-weight:700; color:{trust_color}">{scores.get("authenticity_score", 0):.0f}/100</div>',
                        unsafe_allow_html=True)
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
        rec_color = {
            "Real News": "#22c55e",
            "Fake News": "#f87171",
            "Misleading News": "#f6ad55",
            "Unverified News": "#e2e8f0",
        }
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid {rec_color.get(label, '#e2e8f0')}; margin-top: 1rem;">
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