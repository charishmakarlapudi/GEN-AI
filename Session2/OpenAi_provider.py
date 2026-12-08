from openai import OpenAI
from base import LLMProvider


class OpenAIProvider(LLMProvider):

    def __init__(self, api_key):

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.openai.com/v1"
        )

    def generate_response(self, prompt: str) -> str:

        response = self.client.chat.completions.create(
            model="gpt-6-luna",
            reasoning_effort="none",
            max_completion_tokens=30,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        return response.choices[0].message.content