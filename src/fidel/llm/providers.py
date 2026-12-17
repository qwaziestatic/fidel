"""LLM providers and the client factory.

LLM_PROVIDER picks the provider; LLM_MODEL names the model that writes answers and drafts,
and JUDGE_MODEL the model that grades them, so a model never grades its own answers. No model
name is hardcoded or guessed.

- gemini: Google Gemini over the official google-genai SDK.
- ollama: a stub for a local Ollama server (not implemented yet).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fidel import settings
from fidel.llm.client import (
    CACHE_DIR,
    USAGE_FILE,
    LLMClient,
    LLMError,
    Reply,
    Transport,
    UsageLedger,
)

ROLES = ("answer", "judge")


def _usage(response: Any) -> dict[str, int]:
    """Token counts from a google-genai response (missing counts are left out)."""
    meta = getattr(response, "usage_metadata", None)
    fields = {
        "prompt_tokens": "prompt_token_count",
        "output_tokens": "candidates_token_count",
        "thinking_tokens": "thoughts_token_count",
        "total_tokens": "total_token_count",
    }
    out = {}
    for name, attr in fields.items():
        value = getattr(meta, attr, None) if meta is not None else None
        if isinstance(value, int):
            out[name] = value
    return out


def gemini_transport(api_key: str) -> Transport:
    """A transport over google-genai. The key lives only inside the SDK client."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def send(model: str, prompt: str, config: dict[str, Any]) -> Reply:
        kwargs: dict[str, Any] = {"temperature": config["temperature"]}
        if config.get("system"):
            kwargs["system_instruction"] = config["system"]
        if config.get("schema"):
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_json_schema"] = config["schema"]
        response = client.models.generate_content(
            model=model, contents=prompt, config=types.GenerateContentConfig(**kwargs)
        )
        text = response.text
        if not text:
            raise LLMError("empty response (blocked or no candidates)")
        return Reply(text, _usage(response))

    return send


def ollama_transport(api_key: str | None = None) -> Transport:
    """Placeholder for a local Ollama server (http://localhost:11434/api/generate)."""
    raise NotImplementedError("the Ollama provider is a stub; set LLM_PROVIDER=gemini")


PROVIDERS = ("gemini", "ollama")


def transport_for(provider: str) -> Transport:
    """The provider's transport; only Gemini needs the API key."""
    if provider == "gemini":
        return gemini_transport(settings.llm_api_key())
    if provider == "ollama":
        return ollama_transport()
    raise SystemExit(f"LLM_PROVIDER={provider!r} is not supported ({', '.join(PROVIDERS)})")


def make_client(
    role: str = "answer",
    cache_dir: Path | None = CACHE_DIR,
    paced: bool = True,
) -> LLMClient:
    """A client for LLM_MODEL (role "answer") or JUDGE_MODEL (role "judge").

    paced: wait 60 / LLM_REQUESTS_PER_MINUTE (+0.5 s margin) between requests and stop at
    LLM_REQUESTS_PER_DAY requests per model per quota day (free tier: 15 and 500).
    With the default cache_dir, LLM_CACHE_DIR (if set) moves the reply cache; the usage count
    stays in data/llm_cache/usage.json.
    """
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, not {role!r}")
    provider = settings.llm_provider()
    if provider not in PROVIDERS:
        raise SystemExit(f"LLM_PROVIDER={provider!r} is not supported ({', '.join(PROVIDERS)})")
    model = settings.llm_model() if role == "answer" else settings.judge_model()
    transport = transport_for(provider)
    pacing: dict[str, Any] = {}
    if paced:
        pacing = {
            "min_interval": 60 / settings.llm_requests_per_minute() + 0.5,
            "daily_limit": settings.llm_requests_per_day(),
        }
    override = settings.llm_cache_dir()
    if cache_dir == CACHE_DIR and override:
        pacing["ledger"] = UsageLedger(CACHE_DIR / USAGE_FILE)
        cache_dir = Path(override)
    return LLMClient(model, transport, cache_dir=cache_dir, **pacing)


def default_client(cache_dir: Path | None = CACHE_DIR, paced: bool = True) -> LLMClient:
    """The answer-writing client (LLM_MODEL)."""
    return make_client("answer", cache_dir=cache_dir, paced=paced)
