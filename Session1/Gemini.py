import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
api_key=os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
prompt=input("Enter your prompt: ")

response = client.models.generate_content(
    model="gemini-3.1-flash-lite",
    contents=f"Answer only in 5 tokens \n\nQuestion: {prompt}",
    config=types.GenerateContentConfig(max_output_tokens=5)
)
print(response.text)