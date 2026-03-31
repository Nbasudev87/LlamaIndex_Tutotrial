from __future__ import annotations

import hashlib
import math
from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding


class SimpleHashEmbedding(BaseEmbedding):
    """Pure-Python fallback embedding model for locked-down Windows environments."""

    embed_dim: int = 128

    def __init__(self, embed_dim: int = 128, **kwargs: Any) -> None:
        super().__init__(model_name=f"simple-hash-{embed_dim}", embed_dim=embed_dim, **kwargs)

    @classmethod
    def class_name(cls) -> str:
        return "SimpleHashEmbedding"

    def _hash_to_vector(self, text: str) -> list[float]:
        vector = [0.0] * self.embed_dim
        normalized_text = " ".join(text.lower().split())
        if not normalized_text:
            return vector

        for token in normalized_text.split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for index in range(self.embed_dim):
                byte = digest[index % len(digest)]
                vector[index] += (byte / 255.0) - 0.5

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._hash_to_vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._hash_to_vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._hash_to_vector(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._hash_to_vector(text)
