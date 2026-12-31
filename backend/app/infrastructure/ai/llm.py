"""OpenAI LLM integration for text generation."""

import logging
from functools import cached_property

from openai import AsyncOpenAI

from app.core.config import get_settings

logger = logging.getLogger(__name__)

OFFLINE_REPLY = "This is a placeholder reply, because OPENAI_API_KEY is not set."


class LLMService:
    """Service for interacting with OpenAI chat completions."""

    @cached_property
    def client(self) -> AsyncOpenAI:
        """Create the client on first use, because it needs a key."""
        return AsyncOpenAI(api_key=get_settings().openai_api_key)

    async def generate_response(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """Generate a response using the provided prompts."""
        settings = get_settings()
        if not settings.openai_api_key:
            logger.warning("OPENAI_API_KEY is not set. Returning a placeholder reply.")
            return OFFLINE_REPLY

        response = await self.client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        return response.choices[0].message.content or ""


def get_llm_service() -> LLMService:
    """Return an instance of the LLMService."""
    return LLMService()
