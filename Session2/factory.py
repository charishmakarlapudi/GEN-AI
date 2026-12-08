import os

from Gemini_Provider import GeminiProvider
from Ollama_provider import OllamaProvider
from OpenAi_provider import OpenAIProvider


def get_llm_provider(provider_name):

    provider_name = provider_name.lower()

    if provider_name == "gemini":

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing in .env")

        return GeminiProvider(api_key)

    elif provider_name == "ollama":

        return OllamaProvider()

    elif provider_name == "openai":

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing in .env")

        return OpenAIProvider(api_key)

    else:
        raise ValueError("Invalid provider name")