"""
Ollama API client with retry logic, timeout handling, and response validation.

All LLM interactions in this project flow through this module.  The client
supports both streaming (for interactive use) and non-streaming (for pipeline
use) modes.  JSON extraction helpers are included because Ollama models do not
always return perfectly formed JSON.
"""

import json
import re
import time
from typing import Any, Dict, Optional

import requests

from core.config_loader import get_config
from core.logger import get_logger

log = get_logger(__name__)


class OllamaError(Exception):
    """Raised when the Ollama API returns an unexpected response."""


class OllamaClient:
    """
    Thin wrapper around the Ollama /api/generate endpoint.

    Instantiate once and reuse across the pipeline to share the underlying
    requests.Session (connection pooling).
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._base_url = cfg.ollama_base_url.rstrip("/")
        self._timeout = cfg.ollama_timeout
        self._max_retries = cfg.ollama_retries
        self._retry_delay = cfg.ollama_retry_delay
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    # ── Public API ─────────────────────────────────────────────────────────────

    def generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.3,
        system: Optional[str] = None,
    ) -> str:
        """
        Send a prompt to Ollama and return the full response text.

        Retries on connection errors or server errors (5xx) up to max_retries
        times with an exponential back-off.  Raises OllamaError if all retries
        are exhausted or the server returns a non-retryable error.

        Args:
            model:       Ollama model tag (e.g. "llama3:latest").
            prompt:      User prompt text.
            temperature: Sampling temperature (lower = more deterministic).
            system:      Optional system prompt prepended to context.

        Returns:
            The model's response as a plain string.
        """
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 2048,
            },
        }
        if system:
            payload["system"] = system

        url = f"{self._base_url}/api/generate"

        for attempt in range(1, self._max_retries + 1):
            try:
                log.debug(
                    "Ollama request — model=%s  attempt=%d/%d  prompt_len=%d",
                    model,
                    attempt,
                    self._max_retries,
                    len(prompt),
                )
                resp = self._session.post(url, json=payload, timeout=self._timeout)

                if resp.status_code == 200:
                    data = resp.json()
                    response_text = data.get("response", "").strip()
                    log.debug(
                        "Ollama OK — model=%s  response_len=%d",
                        model,
                        len(response_text),
                    )
                    return response_text

                # 5xx errors are retryable
                if resp.status_code >= 500:
                    log.warning(
                        "Ollama server error %d on attempt %d — retrying in %ds",
                        resp.status_code,
                        attempt,
                        self._retry_delay,
                    )
                else:
                    # 4xx errors (bad request, model not found) are not retryable
                    raise OllamaError(
                        f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}"
                    )

            except requests.ConnectionError as exc:
                log.warning(
                    "Ollama connection error on attempt %d/%d: %s",
                    attempt,
                    self._max_retries,
                    exc,
                )
            except requests.Timeout:
                log.warning(
                    "Ollama timeout (%ds) on attempt %d/%d",
                    self._timeout,
                    attempt,
                    self._max_retries,
                )

            if attempt < self._max_retries:
                delay = self._retry_delay * (2 ** (attempt - 1))  # exponential backoff
                log.info("Waiting %ds before retry...", delay)
                time.sleep(delay)

        raise OllamaError(
            f"Ollama failed after {self._max_retries} attempts for model '{model}'"
        )

    def extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Extract a JSON object from a model response that may contain surrounding text.

        Tries three strategies in order:
        1. Direct parse of the entire text.
        2. Extract content between the first { ... } block.
        3. Look for a markdown ```json ... ``` code block.

        Args:
            text: Raw model response string.

        Returns:
            Parsed dict, or None if no valid JSON could be extracted.
        """
        # Strategy 1: direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Strategy 2: find first {...} block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        # Strategy 3: markdown code block
        md_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if md_match:
            try:
                return json.loads(md_match.group(1))
            except json.JSONDecodeError:
                pass

        log.warning("Could not extract JSON from model response (len=%d)", len(text))
        return None

    def is_available(self) -> bool:
        """
        Ping the Ollama service to check availability.

        Returns:
            True if Ollama responds within 5 seconds, False otherwise.
        """
        try:
            resp = self._session.get(f"{self._base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list:
        """
        Return a list of model names available in Ollama.

        Returns:
            List of model name strings, empty list on error.
        """
        try:
            resp = self._session.get(f"{self._base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                return [m.get("name", "") for m in models]
        except Exception as exc:
            log.error("Could not list Ollama models: %s", exc)
        return []
