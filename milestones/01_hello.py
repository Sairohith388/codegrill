from google import genai
from google.genai import types

client = genai.Client(
    http_options=types.HttpOptions(timeout=30_000)  # give up after 30 seconds
)

MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]  # first choice, then backup
prompt = "You are a strict technical interviewer. Ask me one question about Python lists."

for model in MODELS:
    try:
        reply = client.models.generate_content(model=model, contents=prompt)
        print(f"[{model}]", reply.text)
        break  # it worked, so stop trying
    except Exception as e:
        print(f"{model} failed: {e}. Trying the next one...")