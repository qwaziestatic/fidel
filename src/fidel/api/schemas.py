"""Request and response models for the API (they also make the OpenAPI docs at /docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_QUESTION_CHARS = 300


class Hit(BaseModel):
    chunk_id: str
    title: str
    url: str = Field(description="Source article on Amharic Wikipedia (CC BY-SA 4.0)")
    text: str
    score: float
    scores: dict[str, float] = Field(default_factory=dict, description="Each retriever's score")


class SearchResponse(BaseModel):
    request_id: str
    query: str
    mode: str
    k: int
    results: list[Hit]
    latency_ms: dict[str, float]


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description=f"An Amharic question, at most {MAX_QUESTION_CHARS} characters",
        examples=["ዓባይ ወንዝ የት ይጀምራል?"],
    )


class Citation(BaseModel):
    n: int = Field(description="The passage number as cited in the answer, [n]")
    chunk_id: str
    title: str
    url: str


class PassageOut(BaseModel):
    n: int
    chunk_id: str
    title: str
    url: str
    text: str
    score: float
    cited: bool = Field(description="Whether the answer cites this passage")


class AskResponse(BaseModel):
    request_id: str
    question: str
    status: Literal["ok", "unavailable"] = Field(
        description="unavailable: the LLM is out of quota, too slow or failed; the passages "
        "searched are still returned"
    )
    kind: Literal["answer", "refusal", "refusal+answer"] | None = Field(
        default=None, description="What the model replied (None when unavailable)"
    )
    answer: str | None = Field(default=None, description="With invalid citations removed")
    message: str | None = Field(default=None, description="Amharic notice when unavailable")
    unavailable_reason: Literal["quota", "timeout", "error"] | None = None
    citations: list[Citation] = Field(default_factory=list, description="Valid citations only")
    invalid_citations: list[int] = Field(default_factory=list)
    foreign_chars: list[str] = Field(
        default_factory=list, description="Characters outside Ethiopic script (flagged only)"
    )
    passages: list[PassageOut] = Field(description="Every passage searched and given to the LLM")
    cached: bool = Field(description="Served from the question cache (no search, no LLM call)")
    llm_cached: bool = Field(default=False, description="The LLM reply came from its disk cache")
    model: str | None = None
    prompt_version: int
    latency_ms: dict[str, float | None]
    tokens: dict[str, int] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, dict[str, str | bool]]
