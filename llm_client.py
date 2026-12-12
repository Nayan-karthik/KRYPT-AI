"""Async Google GenAI structured-output client with rate limiting, 429 cooldown, and model fallback."""

from __future__ import annotations

import asyncio
import json
import random
import re
from typing import List, Optional, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from config import (
    FALLBACK_MODELS,
    INITIAL_BACKOFF_SECONDS,
    MAX_CONCURRENT_REQUESTS,
    MAX_RETRY_ATTEMPTS,
    MODEL_NAME,
    get_gemini_api_key,
)

T = TypeVar("T", bound=BaseModel)


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for rate-limit (429) or transient server/network errors."""
    msg = str(exc).upper()
    retry_tokens = (
        "429",
        "RESOURCE_EXHAUSTED",
        "RATE_LIMIT",
        "TOO MANY REQUESTS",
        "QUOTA",
        "503",
        "UNAVAILABLE",
        "500",
        "TIMEOUT",
        "DEADLINE_EXCEEDED",
    )
    return any(token in msg for token in retry_tokens)


def _is_model_unavailable_error(exc: Exception) -> bool:
    """Return True if the requested model returned 404 / NOT_FOUND / deprecated."""
    msg = str(exc).upper()
    return "404" in msg or "NOT_FOUND" in msg or "NO LONGER AVAILABLE" in msg


def _extract_retry_delay_seconds(exc: Exception) -> Optional[float]:
    """Parse server-suggested retry delay (e.g. 'retry in 36.97s' or 'retryDelay: 36s')."""
    text = str(exc)
    match = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match_json = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?([0-9]+(?:\.[0-9]+)?)s", text)
    if match_json:
        return float(match_json.group(1))
    return None


class GeminiStructuredClient:
    """Wrapper around google-genai SDK enforcing Pydantic structured outputs."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_concurrency: int = MAX_CONCURRENT_REQUESTS,
        api_key: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self._model_candidates: List[str] = [model_name] + [
            m for m in FALLBACK_MODELS if m != model_name
        ]
        self._model_index = 0
        self.api_key = api_key or get_gemini_api_key()
        self.client = genai.Client(api_key=self.api_key)
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._cooldown_until: float = 0.0
        self._rate_limited_seen: bool = False

    @property
    def active_model(self) -> str:
        return self._model_candidates[self._model_index]

    async def aclose(self) -> None:
        """Close underlying async HTTP transport cleanly before event loop shutdown."""
        aio_client = getattr(self.client, "aio", None)
        if aio_client is not None and hasattr(aio_client, "aclose"):
            try:
                await aio_client.aclose()
            except Exception:
                pass
        if hasattr(self.client, "close"):
            try:
                self.client.close()
            except Exception:
                pass

    async def _wait_for_cooldown(self) -> None:
        """Pause if another coroutine recently triggered a shared 429 cooldown window."""
        loop = asyncio.get_running_loop()
        remaining = self._cooldown_until - loop.time()
        if remaining > 0:
            await asyncio.sleep(remaining + random.uniform(0.15, 0.85))

    async def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> T:
        """Call Gemini asynchronously with Semaphore concurrency cap, shared 429 cooldown, and 404 fallback."""
        sem = semaphore or self._semaphore
        last_error: Optional[Exception] = None
        retry_count = 0
        max_retries = max(MAX_RETRY_ATTEMPTS, 8)

        while True:
            await self._wait_for_cooldown()
            current_model = self.active_model
            try:
                async with sem:
                    await self._wait_for_cooldown()
                    if self._rate_limited_seen:
                        # Gentle pacing once Free Tier RPM limit has been observed
                        await asyncio.sleep(random.uniform(0.4, 1.0))
                    response = await self.client.aio.models.generate_content(
                        model=current_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            response_mime_type="application/json",
                            response_schema=response_schema,
                            temperature=temperature,
                        ),
                    )
                return self._parse_response(response, response_schema)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if _is_model_unavailable_error(exc):
                    if (
                        current_model == self.active_model
                        and self._model_index + 1 < len(self._model_candidates)
                    ):
                        self._model_index += 1
                    if self._model_index < len(self._model_candidates) and (
                        self.active_model != current_model
                    ):
                        continue
                    raise

                retry_count += 1
                if not _is_retryable_error(exc) or retry_count > max_retries:
                    raise

                self._rate_limited_seen = True
                server_delay = _extract_retry_delay_seconds(exc)
                if server_delay is not None:
                    delay = min(75.0, server_delay + 1.5)
                else:
                    delay = min(60.0, INITIAL_BACKOFF_SECONDS * (2 ** (retry_count - 1)))

                loop = asyncio.get_running_loop()
                self._cooldown_until = max(self._cooldown_until, loop.time() + delay)
                await asyncio.sleep(delay + random.uniform(0.2, 1.2))

        raise RuntimeError(f"Gemini request failed after retries: {last_error}")

    @staticmethod
    def _parse_response(response: object, response_schema: Type[T]) -> T:
        """Extract and validate a Pydantic instance from a GenAI response."""
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            if isinstance(parsed, response_schema):
                return parsed
            return response_schema.model_validate(parsed)

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise ValueError("Gemini returned an empty response body.")

        if text.startswith("```"):
            lines = text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        try:
            return response_schema.model_validate_json(text)
        except Exception:
            payload = json.loads(text)
            return response_schema.model_validate(payload)
