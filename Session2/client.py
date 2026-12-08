from base import LLMProvider
class LLMClient:

    def __init__(self,provider: LLMProvider):
        self.provider=provider

    def generate_response(self,prompt:str)->str:
        limited_prompt = f"{prompt}\n\nRespond in 5 to 10 words only."
        response = self.provider.generate_response(limited_prompt)
        return " ".join(response.split()[:10])