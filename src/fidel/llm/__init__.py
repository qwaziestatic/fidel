"""LLM access: a small client with retries and an on-disk cache (Step 7 extends it)."""

from fidel.llm.client import LLMClient, LLMError, default_client

__all__ = ["LLMClient", "LLMError", "default_client"]
