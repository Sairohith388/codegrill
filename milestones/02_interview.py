import sys
from google import genai
from google.genai import types

# ---------- 1. Setup ----------
client = genai.Client(http_options=types.HttpOptions(timeout=30_000))
MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

# ---------- 2. Read the code file you want to be interviewed on ----------
if len(sys.argv) < 2:
    print("Usage: python milestones/02_interview.py <your_code_file.py>")
    sys.exit(1)

with open(sys.argv[1], encoding="utf-8") as f:
    code = f.read()

# ---------- 3. The system prompt: the AI's permanent job description ----------
SYSTEM_PROMPT = f"""You are CodeGrill, a strict but fair technical interviewer.
The candidate says they wrote the code below. Your job is to find out if they truly understand it.

Rules:
- Ask exactly ONE question at a time, about THIS code (not general trivia).
- Start easy (what does this function do?), then go deeper (why this approach, edge cases, complexity, what breaks if...).
- If an answer is vague or wrong, ask a short follow-up instead of moving on.
- Keep each message under 80 words. Do not reveal the answer.

The candidate's code:
```
{code}
```"""

# ---------- 4. Conversation history: the LLM has no memory, so we keep it ----------
history = []


def ask_llm(history):
    """Send the WHOLE conversation to the LLM and return its reply. Tries backup models if one is busy."""
    for model in MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=history,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
            )
            return response.text
        except Exception as e:
            print(f"  ({model} failed: {str(e)[:80]}... trying next)")
    return None


def add(role, text):
    history.append(types.Content(role=role, parts=[types.Part(text=text)]))


# ---------- 5. The interview loop ----------
print("CodeGrill: interview starting. Type 'quit' to stop.\n")
add("user", "I'm ready. Ask your first question.")

while True:
    question = ask_llm(history)
    if question is None:
        print("All models are busy right now. Try again in a minute.")
        break
    add("model", question)
    print(f"\nInterviewer: {question}\n")

    answer = input("You: ")
    if answer.strip().lower() == "quit":
        print("Interview ended. Good luck!")
        break
    add("user", answer)
