"""OpenAI embedding integration."""

import hashlib
import logging
import re
from functools import cached_property

from openai import AsyncOpenAI

from app.core.config import EMBEDDING_DIMENSIONS, get_settings

logger = logging.getLogger(__name__)


def offline_embedding(text: str) -> list[float]:
    """Count words into a fixed number of slots, so texts that share words are close together."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    for word in re.findall(r"\w+", text.lower()):
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % EMBEDDING_DIMENSIONS] += 1.0
    return vector


class EmbeddingService:
    """Service for interacting with the OpenAI embeddings API."""

    def __init__(self) -> None:
        self.model = get_settings().embedding_model

    @cached_property
    def client(self) -> AsyncOpenAI:
        """Create the client on first use, because it needs a key."""
        return AsyncOpenAI(api_key=get_settings().openai_api_key)

    async def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        if not texts:
            return []

        if not get_settings().openai_api_key:
            logger.warning("OPENAI_API_KEY is not set, so search only matches shared words.")
            return [offline_embedding(text) for text in texts]

        response = await self.client.embeddings.create(
            input=texts, model=self.model, dimensions=EMBEDDING_DIMENSIONS
        )
        return [data.embedding for data in response.data]


def get_embedding_service() -> EmbeddingService:
    """Return an instance of the EmbeddingService."""
    return EmbeddingService()
