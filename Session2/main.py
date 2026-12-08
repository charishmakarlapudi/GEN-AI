from dotenv import load_dotenv

from client import LLMClient
from factory import get_llm_provider

load_dotenv()

print("====================================")
print("       MULTI LLM APPLICATION")
print("====================================")

print("1. Gemini (Hosted LLM)")
print("2. Ollama (Local LLM)")
print("3. OpenAI (Hosted LLM)")

choice = input("\nSelect your LLM provider (1, 2 or 3): ")

if choice == "1":

    provider_name = "gemini"
    print("\nSelected Provider: Gemini (Hosted LLM)")

elif choice == "2":

    provider_name = "ollama"
    print("\nSelected Provider: Ollama (Local LLM)")

elif choice == "3":

    provider_name = "openai"
    print("\nSelected Provider: OpenAI (Hosted LLM)")

else:

    raise ValueError("Invalid selection. Please enter 1, 2 or 3.")


provider = get_llm_provider(provider_name)

client = LLMClient(provider)

prompt = input("\nEnter your Question: ")

answer = client.generate_response(prompt)

print("\n====================================")
print("              RESPONSE")
print("====================================")

print(answer)