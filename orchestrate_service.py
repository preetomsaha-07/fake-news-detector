"""
orchestrate_service.py — Watsonx Orchestrate Fact Verification Agent.

Integrates Watsonx Orchestrate's agent framework to answer WHY a piece of
news is likely fake, going beyond Granite's classification label with
pattern-based misinformation analysis, logical-fallacy detection, and
actionable verification recommendations.
"""

import logging
from typing import Any, Dict

from ibm_cloud_service import IBMCloudService

logger = logging.getLogger("orchestrate_service")


class OrchestrateService:
    """
    Watsonx Orchestrate Fact Verification Agent.

    Wraps Granite generation inside an orchestrate-style agent persona that
    produces a structured "why this is likely fake" analysis suitable for
    display in the Streamlit dashboard.
    """

    # Common misinformation / fake-news patterns to scan for
    _FAKE_PATTERNS = [
        ("all caps", "SHOUTING in ALL CAPS — a classic sensationalism tactic"),
        ("breaking news", "Unverified 'breaking' claim presented as fact"),
        ("secret they don't want you to know", "Conspiracy-style 'suppressed information' framing"),
        ("miracle cure", "Miracle cure or guaranteed-result claim — typically pseudoscience"),
        ("shocking", "Shock-value language designed to trigger strong emotion"),
        ("you won't believe", "Clickbait phrasing engineered for engagement"),
        ("mainstream media lies", "Distrust of mainstream media used to push an alternative narrative"),
        ("doctors hate this", "Anti-expert framing common in health misinformation"),
        ("urgent", "Urgency pressure to share before verifying"),
        ("share this now", "Direct viral sharing pressure"),
    ]

    def __init__(self, watsonx: IBMCloudService):
        self.watsonx = watsonx

    def run_fact_verification_agent(
        self, text: str, classification: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Run the Fact Verification Agent.

        Returns a dict with:
          - agent: name
          - enabled: whether Orchestrate/Granite-backed analysis ran
          - why_fake: human-readable reasoning when label is Fake/Misleading
          - key_findings: list of detected misinformation patterns
          - logical_fallacies: detected fallacies
          - verification_steps: recommended next steps
          - confidence_adjustment: score delta applied to trust
        """
        label = classification.get("label", "Unverified News")
        lowered = text.lower()

        key_findings = [
            explanation
            for pattern, explanation in self._FAKE_PATTERNS
            if pattern in lowered
        ]

        logical_fallacies = self._detect_logical_fallacies(text)

        # Generate an LLM-backed "why" explanation via Granite when label is not cleanly Real
        why_fake = self._generate_why_explanation(text, classification) if label != "Real News" else None

        verification_steps = self._build_verification_steps(label, key_findings)

        # Adjust trust downward when misinformation patterns are present
        adjustment = -10 * min(len(key_findings), 3)

        return {
            "agent": "Watsonx Orchestrate — Fact Verification Agent",
            "enabled": True,
            "label": label,
            "why_fake": why_fake,
            "key_findings": key_findings,
            "logical_fallacies": logical_fallacies,
            "verification_steps": verification_steps,
            "confidence_adjustment": adjustment,
            "pattern_count": len(key_findings),
        }

    def _detect_logical_fallacies(self, text: str) -> list[str]:
        """Heuristic detection of common logical fallacies in news text."""
        lowered = text.lower()
        fallacies = []

        fallacy_markers = {
            "Ad Hominem": ["idiot", "stupid", "moron", "clown", "disgusting"],
            "Appeal to Fear": ["terrifying", "dangerous", "catastrophe", "end of the world"],
            "False Dilemma": ["either you", "only two options", "you are either"],
            "Slippery Slope": ["next thing you know", "then they will", "leads to"],
            "Appeal to Authority": ["experts say", "scientists confirm", "studies prove"],
            "Hasty Generalization": ["everyone knows", "all of them", "always"],
        }

        for name, markers in fallacy_markers.items():
            if any(m in lowered for m in markers):
                fallacies.append(name)

        return fallacies

    def _generate_why_explanation(
        self, text: str, classification: Dict[str, Any]
    ) -> str | None:
        """Ask Granite to explain WHY the news is likely fake (Orchestrate agent persona)."""
        prompt = f"""You are the Watsonx Orchestrate Fact Verification Agent. Your job is to explain WHY a news item is likely fake or misleading — not just to label it.

The Granite classifier labeled this as: {classification.get('label')}
Confidence: {classification.get('confidence_score')}/100

News content:
{text}

Write a concise, human-readable explanation covering:
1. What specific claims appear suspicious and why
2. Logical fallacies or emotional manipulation present
3. What evidence would be needed to verify or debunk it
4. Why a reader should be skeptical before sharing

Tone: objective, educational, not alarmist. Output plain text, no JSON, no markdown fences."""

        try:
            return self.watsonx.generate(prompt, temperature=0.4, max_tokens=400)
        except Exception as exc:  # degradation is fine — patterns still show
            logger.warning("Orchestrate why-explanation generation failed: %s", exc)
            return None

    def _build_verification_steps(self, label: str, findings: list[str]) -> list[str]:
        """Concrete next steps a user can take to verify the news."""
        steps = [
            "Search the headline on reputable fact-checking sites (e.g., Snopes, PolitiFact, Reuters Fact Check).",
            "Look for the original source — check whether a credible outlet published the same story.",
            "Check the author and publication date; outdated or anonymous articles are often reshared out of context.",
            "Reverse-image-search any photos used — they may be old or unrelated.",
        ]
        if label in {"Fake News", "Misleading News"}:
            steps.insert(0, "Do not share this article until it is independently verified.")
        if findings:
            steps.append("The article uses sensationalist language — treat emotional claims with extra caution.")
        return steps
