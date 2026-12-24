import sys
from typing import Literal
from pydantic import BaseModel
from google import genai
from google.genai import types
 
# ---------- 1. Setup ----------
client = genai.Client(http_options=types.HttpOptions(timeout=30_000))
MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
 
if len(sys.argv) < 2:
    print("Usage: python milestones/03_grill.py <your_code_file.py>")
    sys.exit(1)
with open(sys.argv[1], encoding="utf-8") as f:
    code = f.read()
 
# ---------- 2. Two different jobs = two different system prompts ----------
INTERVIEWER_PROMPT = f"""You are CodeGrill, a strict but fair technical interviewer.
The candidate says they wrote the code below. Find out if they truly understand it.
- Ask exactly ONE question at a time, about THIS code.
- Start easy, then go deeper (why this approach, edge cases, complexity, what breaks if...).
- After each candidate answer you also get a private note from a grader. If the score is
  below 6, ask a short follow-up on the same point. Otherwise move to a new topic.
- Keep each message under 80 words. Never reveal the answer.
 
Code:
```
{code}
```"""
 
JUDGE_PROMPT = f"""You are a strict grader for a coding interview. You grade ONE answer.
Judge it ONLY against what the code below actually does. Be consistent:
 9-10 = correct, precise, explains WHY
 6-8  = mostly correct, a bit vague or missing a detail
 3-5  = partly correct or very vague ("it just works")
 0-2  = wrong, or contradicts the code
 
Code:
```
{code}
```"""
 
 
# ---------- 3. Structured output: the exact "form" the judge must fill in ----------
class Grade(BaseModel):
    score: int        # 0 to 10
    verdict: Literal["correct", "partially correct", "wrong"]      # "correct", "partially correct" or "wrong"
    reason: str       # one sentence: why this score
    missing: str      # what a perfect answer would add ("" if nothing)
 
 
def ask_llm(contents, system_prompt, schema=None):
    """Call the LLM, trying backup models if one is busy. With a schema, returns a filled-in object."""
    config = types.GenerateContentConfig(system_instruction=system_prompt)
    if schema:
        config.response_mime_type = "application/json"   # reply in JSON only
        config.response_schema = schema                  # ...shaped exactly like this class
        config.temperature = 0                           # no randomness: same answer, same score
    for model in MODELS:
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            return response.parsed if schema else response.text
        except Exception as e:
            print(f"  ({model} failed: {str(e)[:80]}... trying next)")
    return None
 
 
def judge(question, answer):
    """LLM-as-a-judge: a separate call whose ONLY job is grading."""
    prompt = f"Interview question:\n{question}\n\nCandidate's answer:\n{answer}"
    return ask_llm(prompt, JUDGE_PROMPT, schema=Grade)
 
 
def add(history, role, text):
    history.append(types.Content(role=role, parts=[types.Part(text=text)]))
 
 
# ---------- 4. The interview loop, now with grading ----------
history, results = [], []
print("CodeGrill: interview starting. Type 'quit' to stop and see your report card.\n")
add(history, "user", "I'm ready. Ask your first question.")
 
while True:
    question = ask_llm(history, INTERVIEWER_PROMPT)
    if question is None:
        print("All models are busy right now. Try again in a minute.")
        break
    add(history, "model", question)
    print(f"\nInterviewer: {question}\n")
 
    answer = input("You: ")
    if answer.strip().lower() == "quit":
        break
 
    grade = judge(question, answer)
    if grade:
        results.append((question, answer, grade))
        print(f"  [Score {grade.score}/10, {grade.verdict}] {grade.reason}")
        note = f"(Private grader note: score {grade.score}/10. {grade.reason})"
    else:
        note = "(Grader unavailable this turn.)"
    # The interviewer sees the answer AND the grade, so it knows whether to dig deeper.
    add(history, "user", f"{answer}\n\n{note}")
 
# ---------- 5. Report card ----------
if results:
    print("\n" + "=" * 50 + "\nREPORT CARD\n" + "=" * 50)
    for i, (q, a, g) in enumerate(results, 1):
        print(f"\nQ{i}: {q.strip()[:100]}")
        print(f"   Score: {g.score}/10  ({g.verdict})")
        if g.missing:
            print(f"   To improve: {g.missing}")
    avg = sum(g.score for _, _, g in results) / len(results)
    print(f"\nOverall: {avg:.1f}/10 across {len(results)} answers")
print("Interview ended. Good luck!")
 