# Fake News Detector using IBM watsonx Granite & Watsonx Orchestrate

A complete, production-ready AI project for the **IBM SkillsBuild AICTE Internship** that detects fake news in real time.

> ⚠️ **Not a PPT** — this is a fully working Streamlit web application backed by IBM watsonx.ai (Granite foundation model) and Watsonx Orchestrate.

## 🚀 Features

| Feature | Description |
|---------|-------------|
| **AI Classification** | Granite classifies news as Real / Fake / Misleading / Unverified |
| **Confidence & Authenticity Scores** | Numerical scores (0–100) with detailed explanations |
| **Fact Verification Agent** | Watsonx Orchestrate explains *WHY* news is likely fake |
| **News Category Detection** | Politics, Health, Finance, Technology, Sports |
| **Risk Meter** | Visual risk score gauge |
| **Trust Score Meter** | Visual trust score gauge |
| **AI Explanation Section** | Detailed reasoning behind each verdict |
| **Key Suspicious Claims** | Flagged claims extracted from the article |
| **Fact Check Summary** | Brief verification summary |
| **Recommendation** | Actionable advice before sharing |
| **URL Analysis** | Paste a news article URL — it's fetched and analyzed automatically |

## 🛠 Tech Stack

- **IBM watsonx.ai** — core AI platform
- **IBM Granite Foundation Model** — text generation / classification
- **IBM Watsonx Orchestrate** — Fact Verification Agent
- **IBM Cloud** — hosting & credentials
- **Python** — backend logic
- **Streamlit** — interactive dashboard
- **GitHub** — version control

## 📁 Project Structure

```
Fake-news-detector/
├── app.py                      # Streamlit dashboard (UI)
├── backend.py                  # Analysis pipeline orchestrator
├── ibm_cloud_service.py        # watsonx.ai Granite client
├── fake_news_detector.py       # Granite prompt engineering, parsing, category detection, scoring
├── orchestrate_service.py      # Watsonx Orchestrate Fact Verification Agent
├── utils.py                    # Shared helpers (sanitization, summarization)
├── requirements.txt            # Python dependencies
├── .env.example                # Template for IBM credentials
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Fake-news-detector.git
cd Fake-news-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure IBM credentials

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

Then edit `.env`:

```ini
IBM_API_KEY=<your-ibm-cloud-api-key>
IBM_PROJECT_ID=<your-watsonx-project-id>
IBM_URL=https://eu-de.apprapp.cloud.ibm.com/apprapp/feature/v1/instances/{guid}
MODEL_ID=granite-2.0-llm-128b
```

> ⚠️ Never commit your real `.env` file — it is already in `.gitignore`.

### 4. Run locally

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

### 5. Deploy to Streamlit Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub repo.
3. In **Manage app → Settings → Secrets**, add the IBM credentials in TOML format:

   ```toml
   IBM_API_KEY = "your-ibm-cloud-api-key"
   IBM_PROJECT_ID = "your-watsonx-project-id"
   IBM_URL = "https://eu-de.ml.cloud.ibm.com"
   MODEL_ID = "granite-2.0-llm-128b"
   ```

   The app reads these values from Streamlit secrets as well as from local environment variables.
4. Deploy.

## 🧠 How It Works

1. **User input**: headline, article text, or news URL
2. **Category detection**: deterministic keyword scan (Politics / Health / Finance / Technology / Sports / Other)
3. **Classification**: IBM Granite model via watsonx.ai classifies into one of four labels with confidence and authenticity scores
4. **Scoring**: trust score, risk score computed from classification + category
5. **Fact Verification Agent** (Watsonx Orchestrate): explains *why* the news is likely fake — misinformation patterns, logical fallacies, and verification steps
6. **Dashboard**: meters, bars, and recommendation cards render the full report

## 🔐 Security

- API keys are loaded **only** from environment variables — never hardcoded
- `.env` is gitignored; `.env.example` is provided as a template
- User input is sanitized before processing

## 🎓 IBM SkillsBuild Evaluation

This project directly satisfies the internship requirements:

- ✅ Complete working project (not a PPT)
- ✅ IBM watsonx.ai + Granite foundation model
- ✅ Watsonx Orchestrate integration (Fact Verification Agent)
- ✅ IBM Cloud integration
- ✅ Python + Streamlit
- ✅ GitHub-ready structure
- ✅ `.env` template with `IBM_API_KEY`, `IBM_PROJECT_ID`, `IBM_URL`, `MODEL_ID`
- ✅ Local execution, Streamlit deployment ready

## 📄 License

MIT — built for the IBM SkillsBuild AICTE Internship.
