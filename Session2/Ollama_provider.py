import ollama
from base import LLMProvider
class OllamaProvider(LLMProvider):
    def __init__(self, model="llama3.2"):
        self.model = model
    def generate_response(self, prompt: str) -> str:
        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={"num_predict": 30}
        )
        return response.response