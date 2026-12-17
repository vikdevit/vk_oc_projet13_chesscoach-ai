from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Abstract interface for interchangeable language model providers."""

    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response from the language model."""
        raise NotImplementedError
