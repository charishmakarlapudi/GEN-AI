from google import genai
from google.genai import types
from base import LLMProvider

class GeminiProvider(LLMProvider):
    def __init__(self,api_key):
        self.client=genai.Client(api_key=api_key)

    def generate_response(self,prompt: str) -> str:

        response=self.client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=30)
        )

        return response.text