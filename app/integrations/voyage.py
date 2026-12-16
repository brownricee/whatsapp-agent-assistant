"""Voyage AI embeddings over ``httpx`` (no SDK): ``POST /v1/embeddings``.

Texts are sent in batches; each comes back as a unit-length vector of ``EMBEDDING_DIM`` floats.
Documents (Syllabus chunks) and queries (the question) are embedded with their own
``input_type``, as Voyage recommends for retrieval. Any failure (unreachable, timeout, an error
status, an answer of the wrong shape) is ``EmbeddingFailed``; callers fall back to keyword search
and never retry here. The API key is never logged.
"""

import logging
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from app.core.config import Settings

logger = logging.getLogger(__name__)

VOYAGE_URL = "https://api.voyageai.com/v1/embeddings"
BATCH_SIZE = 128  # texts per request; well under Voyage's 1000-text and token limits for chunks
TIMEOUT_SECONDS = 30.0

type InputType = Literal["document", "query"]


class EmbeddingFailed(Exception):
    """Voyage could not be reached or gave no usable answer."""


class _Embedding(BaseModel):
    embedding: list[float]
    index: int


class _Usage(BaseModel):
    total_tokens: int = 0


class _Answer(BaseModel):
    data: list[_Embedding]
    usage: _Usage = _Usage()


@dataclass(frozen=True)
class Embedded:
    """The vectors, one per text in the order given, and the tokens Voyage counted."""

    vectors: list[list[float]]
    tokens: int


@dataclass(frozen=True)
class VoyageClient:
    http: httpx.AsyncClient
    api_key: SecretStr
    model: str
    dim: int

    @classmethod
    def from_settings(cls, http: httpx.AsyncClient, settings: Settings) -> "VoyageClient | None":
        """The client for ``VOYAGE_API_KEY``, or None when it is blank (embeddings are off)."""
        if not settings.voyage_api_key.get_secret_value().strip():
            return None
        return cls(http, settings.voyage_api_key, settings.embedding_model, settings.embedding_dim)

    async def embed(self, texts: list[str], input_type: InputType) -> Embedded:
        """One vector per text, in order; raises ``EmbeddingFailed``."""
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            answer = await self._request(batch, input_type)
            if sorted(e.index for e in answer.data) != list(range(len(batch))):
                raise EmbeddingFailed("an embedding per text was not returned")
            ordered = sorted(answer.data, key=lambda e: e.index)
            if any(len(e.embedding) != self.dim for e in ordered):
                raise EmbeddingFailed(f"an embedding was not {self.dim} long")
            vectors.extend(e.embedding for e in ordered)
            tokens += answer.usage.total_tokens
        return Embedded(vectors, tokens)

    async def _request(self, batch: list[str], input_type: InputType) -> _Answer:
        try:
            response = await self.http.post(
                VOYAGE_URL,
                headers={"Authorization": f"Bearer {self.api_key.get_secret_value()}"},
                json={
                    "input": batch,
                    "model": self.model,
                    "input_type": input_type,
                    "output_dimension": self.dim,
                },
                timeout=TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:
            raise EmbeddingFailed(type(exc).__name__) from None
        if response.status_code != 200:
            raise EmbeddingFailed(f"status {response.status_code}")
        try:
            return _Answer.model_validate_json(response.content)
        except ValidationError:
            raise EmbeddingFailed("an answer of the wrong shape") from None
