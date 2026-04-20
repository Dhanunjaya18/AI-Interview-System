"""
LLM Service — thin, retry-safe wrapper around the OpenAI Chat Completions API.

Responsibilities:
- Manages the OpenAI async client lifecycle
- Implements exponential back-off on rate-limit / transient errors
- Extracts and reports token usage to MetricsCollector
- Provides both raw-completion and structured (JSON mode) helpers
"""

import json
import logging
from pyexpat.errors import messages
import time
from typing import Any, Dict, List, Optional
import os
#import openai
#from openai import AsyncOpenAI
import google.generativeai as genai

from app.core.config import settings
from app.core.exceptions import LLMServiceError
from app.core.metrics import metrics_collector

logger = logging.getLogger(__name__)

# Maximum retry attempts on transient OpenAI errors
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 1.0   # seconds; doubles on each retry


class LLMService:
    """
    Async OpenAI client wrapper.
    Thread-safe; designed to be instantiated once and shared.
    """


def __init__(self):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMServiceError("GEMINI_API_KEY not set in .env")

    genai.configure(api_key=api_key)
    self._model = genai.GenerativeModel("gemini-pro")

    logger.info("LLMService initialized with Gemini")

    # ── Public helpers ─────────────────────────────────────────────────────────

    async def chat_completion(self, messages, **kwargs) -> str:
        try:
            prompt = "\n".join([m["content"] for m in messages])
            response = self._model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini error: {e}")
            raise LLMServiceError(str(e))
        """
        Send messages to Chat Completions and return the assistant text.

        Args:
            messages:    List of {"role": ..., "content": ...} dicts.
            temperature: Override default temperature.
            max_tokens:  Override default max_tokens.
            json_mode:   If True, enables response_format=json_object for structured output.

        Returns:
            The assistant's reply as a string.
        """
        kwargs: Dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature if temperature is not None else settings.OPENAI_TEMPERATURE,
            "max_tokens": max_tokens if max_tokens is not None else settings.OPENAI_MAX_TOKENS,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        return await self._call_with_retry(kwargs)

    
    # ── Internal ───────────────────────────────────────────────────────────────

    
    async def chat_completion_json(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Convenience wrapper: calls chat_completion with json_mode=True
        and returns the parsed dict. Handles json parse errors gracefully.
        """
        raw = await self.chat_completion(messages, json_mode=True, **kwargs)
        try:
            # Strip markdown fences that some models add even in JSON mode
            cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse LLM JSON response: {raw[:500]}")
            raise LLMServiceError(f"LLM returned invalid JSON: {exc}") from exc
