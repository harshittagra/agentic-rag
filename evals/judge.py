"""Custom DeepEval judge LLM (100% free: Groq free tier or local Ollama).

DeepEval defaults to OpenAI. Subclassing DeepEvalBaseLLM lets us route all
judge calls to Groq or Ollama with strict JSON handling and retry/backoff
for rate limits, without requiring OPENAI_API_KEY.
"""

import asyncio
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Optional, Type, Union

from deepeval.models.base_model import DeepEvalBaseLLM
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError
from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from evals import config


def _strip_json_fences(text: str) -> str:
    """Extract raw JSON when a model wraps output in markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    # Fallback: trim leading/trailing prose around the outermost JSON object.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class FreeJudgeLLM(DeepEvalBaseLLM):
    """DeepEvalBaseLLM implementation backed by Groq free tier or local Ollama."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.provider = (provider or config.EVAL_JUDGE_PROVIDER).lower()
        if self.provider not in ("groq", "ollama"):
            raise ValueError(
                f"Unsupported EVAL_JUDGE_PROVIDER='{self.provider}'. Use 'groq' or 'ollama'."
            )

        if model_name:
            self.model_name = model_name
        elif self.provider == "groq":
            self.model_name = config.EVAL_JUDGE_GROQ_MODEL
        else:
            self.model_name = config.EVAL_JUDGE_OLLAMA_MODEL

        self._client = self.load_model()

    def load_model(self) -> Any:
        """Initialize the underlying client (Groq SDK or Ollama base URL)."""
        if self.provider == "groq":
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is not set. Add it to .env or switch EVAL_JUDGE_PROVIDER=ollama."
                )
            return Groq(api_key=api_key)
        return config.EVAL_JUDGE_OLLAMA_URL.rstrip("/")

    def get_model_name(self) -> str:
        return f"{self.provider}:{self.model_name}"

    @retry(
        reraise=True,
        stop=stop_after_attempt(6),
        wait=wait_exponential(
            multiplier=2,
            min=8.0,
            max=45.0,
        ),
        retry=retry_if_exception_type(
            (RateLimitError, APIConnectionError, APITimeoutError, APIStatusError, RuntimeError)
        ),
    )
    def _call_provider(self, prompt: str, expect_json: bool) -> str:
        """Invoke Groq or Ollama with exponential backoff on rate limits."""
        if self.provider == "groq":
            # Respect Groq free-tier 8,000 TPM cap by pacing consecutive judge calls.
            import time
            time.sleep(1.5)
            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
            if expect_json:
                # Groq JSON mode requires the word "json" to appear in messages.
                if "json" not in prompt.lower():
                    kwargs["messages"][0]["content"] = (
                        f"{prompt}\n\nRespond ONLY with valid JSON."
                    )
                kwargs["response_format"] = {"type": "json_object"}
            response = self._client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""

        # Local Ollama HTTP API (avoids extra client dependencies).
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0},
        }
        if expect_json:
            payload["format"] = "json"
        req = urllib.request.Request(
            f"{self._client}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["message"]["content"]
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self._client}. Is Ollama running?"
            ) from exc

    def generate(
        self, prompt: str, schema: Optional[Type[BaseModel]] = None
    ) -> Union[str, BaseModel]:
        """Generate a response, parsing into `schema` when DeepEval requests JSON."""
        effective_prompt = prompt
        if schema is not None:
            fields = ", ".join(schema.model_fields.keys())
            effective_prompt = (
                f"{prompt}\n\n"
                f"IMPORTANT: Return valid JSON with exact top-level keys: [{fields}]."
            )

        raw = self._call_provider(effective_prompt, expect_json=schema is not None)
        if schema is None:
            return raw

        cleaned = _strip_json_fences(raw)
        try:
            return schema.model_validate_json(cleaned)
        except ValidationError:
            # Some DeepEval Synthesizer prompts ask for a single-field Response(response=...)
            # while the model returns {"rewritten_input": ...} or similar single key.
            data = json.loads(cleaned)
            if isinstance(data, dict) and list(schema.model_fields.keys()) == ["response"] and len(data) == 1:
                only_val = next(iter(data.values()))
                return schema.model_validate({"response": str(only_val)})
            raise

    async def a_generate(
        self, prompt: str, schema: Optional[Type[BaseModel]] = None
    ) -> Union[str, BaseModel]:
        """Async wrapper required by DeepEval; runs sync call in a worker thread."""
        return await asyncio.to_thread(self.generate, prompt, schema)

