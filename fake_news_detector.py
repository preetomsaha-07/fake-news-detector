"""
fake_news_detector.py — Granite prompt engineering, parsing, category detection, scoring.
"""

import json
import logging
from typing import Any, Dict

from ibm_cloud_service import IBMCloudService

logger = logging.getLogger("fake_news_detector")

VALID_LABELS = {
    "Real News",
    "Fake News",
    "Misleading News",
    "Unverified News",
}

CATEGORIES = ["Politics", "Health", "Finance", "Technology", "Sports", "Other"]

_CATEGORY_KEYWORDS = {
    "Politics": ["election", "president", "government", "policy", "vote", "political",
                 "parliament", "congress", "legislation", "diplomatic", "minister", "senate"],
    "Health": ["health", "medical", "doctor", "hospital", "treatment", "symptoms", "virus",
               "pandemic", "fitness", "wellness", "nutrition", "pharmaceutical", "vaccine"],
    "Finance": ["finance", "economy", "market", "stock", "bank", "investment", "financial",
                "recession", "inflation", "currency", "budget", "earnings", "crypto"],
    "Technology": ["technology", "tech", "ai", "artificial intelligence", "software", "app",
                   "gadget", "internet", "computer", "digital", "innovation", "silicon"],
    "Sports": ["sports", "football", "soccer", "basketball", "baseball", "tournament",
               "championship", "olympics", "match", "player", "coach", "league", "athlete"],
}


def build_classification_prompt(text: str, category: str | None = None) -> str:
    """Build a strict JSON-format prompt for IBM Granite classification."""
    cat_line = f"The news appears to be about: {category or 'unknown'}.\n" if category else ""
    return f"""You are an expert AI assistant specialized in detecting fake news and verifying factual authenticity using IBM Granite.

Analyze the following news content and classify it into exactly one of these categories:
- Real News: Verified, factual information from credible sources
- Fake News: Completely fabricated or demonstrably false information
- Misleading News: Partially true but taken out of context, distorted, or framed deceptively
- Unverified News: Cannot be verified with currently available information

{cat_line}Return your answer as a single JSON object with exactly these keys and nothing else:
{{
    "label": "Real News | Fake News | Misleading News | Unverified News",
    "confidence_score": <integer 0-100>,
    "authenticity_score": <integer 0-100>,
    "explanation": "<detailed reasoning for the classification>",
    "key_suspicious_claims": ["claim 1", "claim 2", ...],
    "fact_check_summary": "<brief fact-check summary>",
    "recommendation": "<recommendation before sharing>"
}}

Rules:
- Output VALID JSON only. No markdown code fences, no preamble, no trailing text.
- Scores must be integers between 0 and 100.
- If classification is Real News, key_suspicious_claims may be an empty list.
- Be conservative: when unsure, use "Unverified News" rather than guessing.

News content to analyze:
{text}"""


def parse_classification_result(raw: str) -> Dict[str, Any]:
    """Parse Granite's JSON output into a normalized dict with safe defaults."""
    defaults = {
        "label": "Unverified News",
        "confidence_score": 50,
        "authenticity_score": 50,
        "explanation": "Classification could not be parsed. Please verify manually.",
        "key_suspicious_claims": [],
        "fact_check_summary": "No fact-check summary available.",
        "recommendation": "Verify information from multiple trusted sources before sharing.",
    }

    if not raw:
        logger.warning("Empty response from Granite; using defaults")
        return dict(defaults)

    # Extract the largest { ... } block in case Granite adds surrounding text
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        logger.warning("No JSON object found in Granite response; using defaults")
        return dict(defaults)

    blob = raw[start : end + 1]
    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError as exc:
        logger.warning("Granite response was not valid JSON: %s; using defaults", exc)
        return dict(defaults)

    # Normalize / validate fields
    label = parsed.get("label", defaults["label"])
    if label not in VALID_LABELS:
        # Best-effort fuzzy match
        match = next((l for l in VALID_LABELS if l.lower() == str(label).lower()), None)
        label = match if match else defaults["label"]

    def _clamp_int(value: Any, default: int) -> int:
        try:
            return max(0, min(100, int(value)))
        except (TypeError, ValueError):
            return default

    return {
        "label": label,
        "confidence_score": _clamp_int(parsed.get("confidence_score"), defaults["confidence_score"]),
        "authenticity_score": _clamp_int(parsed.get("authenticity_score"), defaults["authenticity_score"]),
        "explanation": str(parsed.get("explanation", defaults["explanation"])),
        "key_suspicious_claims": parsed.get("key_suspicious_claims", defaults["key_suspicious_claims"])
        if isinstance(parsed.get("key_suspicious_claims"), list)
        else defaults["key_suspicious_claims"],
        "fact_check_summary": str(parsed.get("fact_check_summary", defaults["fact_check_summary"])),
        "recommendation": str(parsed.get("recommendation", defaults["recommendation"])),
    }


class NewsCategoryDetector:
    """Lightweight keyword-based category detector (no API call needed)."""

    def __init__(self):
        self.categories = CATEGORIES
        self.keywords = _CATEGORY_KEYWORDS

    def detect_category(self, text: str) -> str:
        """Return the single most likely category for the given text."""
        scores = self.get_category_confidence(text)
        best = max(scores, key=scores.get)
        return best if scores.get(best, 0) > 0 else "Other"

    def get_category_confidence(self, text: str) -> Dict[str, int]:
        """Return a 0-100 score per category based on keyword coverage."""
        lowered = text.lower()
        scores: Dict[str, int] = {}
        for category, keywords in self.keywords.items():
            matches = sum(1 for kw in keywords if kw in lowered)
            max_possible = len(keywords)
            scores[category] = int((matches / max_possible) * 100) if max_possible else 0
        return scores


class TrustScoreCalculator:
    """Combines Granite scores + category into trust / risk / authenticity metrics."""

    CATEGORY_RISK_ADJUSTMENT = {
        "Politics": -5,
        "Health": -10,
        "Finance": -8,
        "Technology": -3,
        "Sports": 0,
        "Other": 0,
    }

    def calculate_scores(self, classification: Dict[str, Any], category: str) -> Dict[str, Any]:
        label = classification.get("label", "Unverified News")
        confidence = float(classification.get("confidence_score", 50))
        authenticity = float(classification.get("authenticity_score", 50))

        if label == "Real News":
            trust = min(authenticity * 1.2, 100)
            risk = 100 - trust
        elif label == "Fake News":
            trust = max(100 - authenticity, 0)
            risk = authenticity
        elif label == "Misleading News":
            trust = 50 + (authenticity - 50) * 0.5
            risk = 100 - trust
        else:  # Unverified News
            trust = 40
            risk = 60

        if confidence > 80:
            trust = min(trust + 10, 100)
        elif confidence < 30:
            trust = max(trust - 15, 0)

        risk = 100 - trust
        adjustment = self.CATEGORY_RISK_ADJUSTMENT.get(category, 0)
        trust = max(0, min(100, trust + adjustment))
        risk = 100 - trust

        return {
            "trust_score": round(trust, 2),
            "risk_score": round(risk, 2),
            "confidence_score": round(confidence, 2),
            "authenticity_score": round(authenticity, 2),
            "label": label,
        }
