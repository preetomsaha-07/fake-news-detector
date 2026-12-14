"""
backend.py — Orchestration layer for the Fake News Detector.

Coordinates:
  - ibm_cloud_service.py  (watsonx.ai Granite inference)
  - fake_news_detector.py (classification + scoring)
  - orchestrate_service.py (Watsonx Orchestrate Fact Verification Agent)

Exposes one clean pipeline: analyze_news(text) -> full analysis report.
"""

import logging
from typing import Any, Dict

from ibm_cloud_service import IBMCloudService
from fake_news_detector import (
    NewsCategoryDetector,
    TrustScoreCalculator,
    build_classification_prompt,
    parse_classification_result,
)
from orchestrate_service import OrchestrateService
from utils import sanitize_input, generate_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("backend")


class FakeNewsAnalysisBackend:
    """End-to-end pipeline: raw text -> classified, scored, verified report."""

    def __init__(self):
        self.watsonx = IBMCloudService()
        self.orchestrate = OrchestrateService(self.watsonx)
        self.category_detector = NewsCategoryDetector()
        self.trust_calculator = TrustScoreCalculator()

    def analyze_news(self, raw_text: str, run_fact_verification: bool = True) -> Dict[str, Any]:
        """
        Run the full analysis pipeline on a news headline / article / URL content.

        Returns a report dict with classification, scores, category,
        and (optionally) the Fact Verification Agent's findings.
        """
        text = sanitize_input(raw_text)
        if len(text.strip()) < 20:
            return {"error": "Please provide at least a full headline (20+ characters) to analyze."}

        report: Dict[str, Any] = {"input_summary": generate_summary(text, 240)}

        # 1. Category detection (deterministic, no API cost)
        category = self.category_detector.detect_category(text)
        report["category"] = category
        report["category_confidence"] = self.category_detector.get_category_confidence(text)

        # 2. Granite classification via watsonx.ai
        prompt = build_classification_prompt(text, category)
        raw_response = self.watsonx.generate(prompt)
        classification = parse_classification_result(raw_response)
        report["classification"] = classification
        report["model_id"] = self.watsonx.model_id
        report["source"] = "ibm-watsonx-granite"

        # 3. Trust / risk scoring
        report["scores"] = self.trust_calculator.calculate_scores(classification, category)

        # 4. Watsonx Orchestrate Fact Verification Agent
        if run_fact_verification:
            report["fact_verification"] = self.orchestrate.run_fact_verification_agent(text, classification)
        else:
            report["fact_verification"] = {"enabled": False}

        return report


_backend: FakeNewsAnalysisBackend | None = None


def get_backend() -> FakeNewsAnalysisBackend:
    """Singleton accessor so Streamlit reruns reuse the same client."""
    global _backend
    if _backend is None:
        _backend = FakeNewsAnalysisBackend()
    return _backend
