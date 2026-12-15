"""
ibm_cloud_service.py — watsonx.ai Granite client wrapper.

Handles authentication to IBM Cloud and text generation via the IBM Granite
foundation model through the latest ibm-watsonx-ai SDK.

Note: The IBM_URL in .env may be an Orchestrate/AppRidge endpoint.
This module derives the correct watsonx.ai API URL from the project ID/region.
"""

import logging
import os
import re
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai.wml_client_error import WMLClientError

# Load environment variables from .env file
load_dotenv()

logger = logging.getLogger("ibm_cloud_service")

# Default watsonx.ai endpoints by region
WATSONX_ENDPOINTS = {
    "us-south": "https://us-south.ml.cloud.ibm.com",
    "us-east": "https://us-east.ml.cloud.ibm.com",
    "eu-de": "https://eu-de.ml.cloud.ibm.com",
    "eu-gb": "https://eu-gb.ml.cloud.ibm.com",
    "jp-tok": "https://jp-tok.ml.cloud.ibm.com",
    "ca-tor": "https://ca-tor.ml.cloud.ibm.com",
    "au-syd": "https://au-syd.ml.cloud.ibm.com",
}

# Pattern to detect if a URL is a watsonx.ai API endpoint
WATSONX_URL_PATTERN = re.compile(r"ml\.cloud\.ibm\.com")


def _get_config_value(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read configuration from environment variables or Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value

    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        value = None

    return str(value) if value else default


def _derive_watsonx_url(ibm_url: str, project_id: str) -> str:
    """
    Derive the correct watsonx.ai API URL from the provided IBM_URL or project_id.

    The provided IBM_URL might be an Orchestrate/AppRidge endpoint.
    We extract the region from the URL or default to eu-de (based on user's URL).
    """
    # Try to extract region from the provided URL
    # e.g., https://eu-de.apprapp.cloud.ibm.com -> eu-de
    region_match = re.search(r"https?://([a-z]{2}-[a-z]+)\.", ibm_url)
    if region_match:
        region = region_match.group(1)
        if region in WATSONX_ENDPOINTS:
            logger.info("Derived watsonx.ai URL for region %s from IBM_URL", region)
            return WATSONX_ENDPOINTS[region]

    # Default to eu-de based on user's provided URL
    logger.warning("Could not derive region from IBM_URL; defaulting to eu-de")
    return WATSONX_ENDPOINTS["eu-de"]


def _is_valid_watsonx_url(url: str) -> bool:
    """Check if the URL is a valid watsonx.ai API endpoint."""
    return bool(WATSONX_URL_PATTERN.search(url))


class IBMCloudService:
    """Thin wrapper around the watsonx.ai APIClient for Granite inference."""

    def __init__(self):
        self.api_key = _get_config_value("IBM_API_KEY")
        self.project_id = _get_config_value("IBM_PROJECT_ID")
        self.url = _get_config_value("IBM_URL")
        self.model_id = _get_config_value("MODEL_ID", "granite-2.0-llm-128b")
        self.client: Optional[APIClient] = None
        self._initialized = False

        missing = [
            name for name, value in [
                ("IBM_API_KEY", self.api_key),
                ("IBM_PROJECT_ID", self.project_id),
            ] if not value
        ]
        if missing:
            logger.warning("Missing IBM Cloud credentials: %s", ", ".join(missing))
            return

        # Derive the correct watsonx.ai URL
        if self.url and _is_valid_watsonx_url(self.url):
            watsonx_url = self.url
            logger.info("Using provided watsonx.ai URL: %s", watsonx_url)
        elif self.url:
            watsonx_url = _derive_watsonx_url(self.url, self.project_id)
            logger.info("Derived watsonx.ai URL: %s", watsonx_url)
        else:
            # No URL provided - default to eu-de based on user's region
            watsonx_url = WATSONX_ENDPOINTS["eu-de"]
            logger.info("No IBM_URL provided; defaulting to eu-de watsonx.ai endpoint")

        try:
            self.client = APIClient(
                credentials={"apikey": self.api_key, "url": watsonx_url}
            )
            self.client.set.default_project(self.project_id)
            self._initialized = True
            logger.info("watsonx.ai client initialized (model=%s, project=%s)", self.model_id, self.project_id)
        except WMLClientError as exc:
            logger.error("Failed to initialize watsonx.ai client: %s", exc)
            self.client = None
            self._initialized = False
        except Exception as exc:
            logger.error("Unexpected error initializing watsonx.ai client: %s", exc)
            self.client = None
            self._initialized = False

    def generate(self, prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
        """
        Send a prompt to IBM Granite and return the generated text.

        Raises RuntimeError with a clear message on API failure so callers
        can degrade gracefully.
        """
        if not self._initialized or self.client is None:
            raise RuntimeError("watsonx.ai client not initialized — check IBM credentials and URL")

        try:
            response = self.client.foundation_models.text_generation.generate(
                model_id=self.model_id,
                return_all=False,
                params={
                    "decoding_method": "sample",
                    "max_new_tokens": max_tokens,
                    "temperature": temperature,
                    "top_k": 50,
                    "top_p": 0.95,
                    "repetition_penalty": 1.0,
                },
                prompts=[prompt],
            )

            if not response.results or not response.results[0].generated_text:
                logger.warning("Granite returned empty completion")
                return ""

            return response.results[0].generated_text.strip()

        except Exception as exc:  # network / auth / quota errors
            logger.error("watsonx.ai generation failed: %s", exc)
            raise RuntimeError(f"watsonx.ai generation failed: {exc}") from exc

    def is_available(self) -> bool:
        """Return True if credentials are configured and client initialized (no live call made)."""
        return bool(self.api_key and self.project_id and self._initialized)
