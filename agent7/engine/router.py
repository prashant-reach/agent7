"""Model router — selects Flash/Pro complexity tier based on message complexity."""

import logging

from agent7.config import Agent7Config
from agent7.utils.simple_completion import simple_completion

logger = logging.getLogger(__name__)

CLASSIFICATION_PROMPT = """Classify the complexity of this user request into one of three categories:
- SIMPLE: Quick lookups, status checks, basic questions (e.g., "what time is the meeting?")
- STANDARD: Search, summarize, draft, moderate reasoning (e.g., "summarize the last 5 emails")
- COMPLEX: Multi-step analysis, comparison, investigation, planning (e.g., "analyze why deploys failed this week")

Respond with exactly one word: SIMPLE, STANDARD, or COMPLEX."""


class ModelRouter:
    """Routes requests to the appropriate DeepSeek complexity tier."""

    def __init__(self, config: Agent7Config):
        self.config = config

    async def select_model(self, message: str) -> str:
        """Classify message complexity and return the appropriate model ID."""
        try:
            text = await simple_completion(
                keys=self.config.openrouter_keys,
                model=self.config.fast_model,
                max_tokens=10,
                messages=[{"role": "user", "content": f"{CLASSIFICATION_PROMPT}\n\nRequest: {message}"}],
            )
            classification = text.strip().upper()

            if classification == "SIMPLE":
                return self.config.fast_model
            elif classification == "COMPLEX":
                return self.config.complex_model
            else:
                return self.config.default_model

        except Exception:
            logger.warning("Model routing failed, defaulting to default_model", exc_info=True)
            return self.config.default_model
