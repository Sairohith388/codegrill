"""M4: CodeGrill as an AGENT. The LLM decides which tool to use next; our code just runs the tools."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # so 'common' can be found
import sys
import chromadb
from google.genai import types
from common import CHAT_MODELS, Grade, ask_llm, client, embed
 
if len(sys.argv) < 2:
    print("Usage: python milestones/06_agent.py <repo_name>   (run index_repo.py first)")
    sys.exit(1)
REPO = sys.argv[1]
collection = chromadb.PersistentClient(path="vector_db").get_collection(REPO)
names = [m["name"] for m in collection.get()["metadatas"]]
MAX_QUESTIONS = 5
MAX_STEPS = 40            # safety net: an agent must never loop forever
 
# ================= 1. THE TOOLS (normal Python functions) =================
last_code = []            # code the agent looked at most recently (the judge uses it too)
results = []              # (question, grade) for the report card
 
 
def search_code(query):
    """Semantic search over the indexed repo (this is RAG, now used as a tool)."""
    hits = collection.query(query_embeddings=[embed(query, is_query=True)], n_results=3)
    last_code[:] = [f"--- {m['name']} ---\n{d}" for d, m in zip(hits["documents"][0], hits["metadatas"][0])]
    print(f"  🔎 search_code({query!r}) -> {[m['name'] for m in hits['metadatas'][0]]}")
    return "\n\n".join(last_code)
 
 
def ask_candidate(question):
    """Show the question, read the answer, and grade it. Grading is NOT optional: our code always does it."""
    print(f"\nInterviewer: {question}\n")
    answer = input("You: ")
    while not answer.strip():
        answer=input("You (type an answer, or 'quit'): ")
    if answer.strip().lower() == "quit":
        return {"answer": "(candidate ended the interview)", "instruction": "Call end_interview now."}
    grade = ask_llm(
        "CODE:\n" + "\n\n".join(last_code) + f"\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}",
        "You are a strict grader. Grade the answer ONLY against the code. "
        "9-10 precise and explains why | 6-8 mostly right | 3-5 vague | 0-2 wrong.",
        schema=Grade,
    )
    if not grade:
        return {"answer": answer, "grade": "unavailable"}
    results.append((question, grade))
    print(f"  [Score {grade.score}/10, {grade.verdict}] {grade.reason}")
    left = MAX_QUESTIONS - len(results)
    return {"answer": answer, "score": grade.score, "grader_reason": grade.reason, "questions_left": left}
 
 
def end_interview(summary, strengths, weaknesses):
    """Print the final report card."""
    print("\n" + "=" * 50 + "\nREPORT CARD\n" + "=" * 50)
    for i, (q, g) in enumerate(results, 1):
        print(f"Q{i} [{g.score}/10] {q.strip()[:90]}")
    if results:
        print(f"\nOverall: {sum(g.score for _, g in results) / len(results):.1f}/10")
    print(f"\nSummary: {summary}\nStrengths: {strengths}\nWork on: {weaknesses}")
    return {"status": "interview ended"}
 
 
TOOLS = {"search_code": search_code, "ask_candidate": ask_candidate, "end_interview": end_interview}
 
# ================= 2. THE TOOL "MENU" we show the LLM =================
def text_param(desc):
    return {"type": "STRING", "description": desc}
 
 
tool_menu = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="search_code",
        description="Search the candidate's repo by meaning. Returns the 3 most relevant code chunks. "
                    "ALWAYS search before asking about something, so your questions match the real code.",
        parameters={"type": "OBJECT", "properties": {"query": text_param("What to look for, in plain English")},
                    "required": ["query"]},
    ),
    types.FunctionDeclaration(
        name="ask_candidate",
        description="Ask the candidate ONE interview question. Returns their answer and a grader's score.",
        parameters={"type": "OBJECT", "properties": {"question": text_param("The question, under 80 words")},
                    "required": ["question"]},
    ),
    types.FunctionDeclaration(
        name="end_interview",
        description="Finish the interview with a final assessment. Call when questions_left is 0 or the candidate quits.",
        parameters={"type": "OBJECT", "properties": {
            "summary": text_param("2-3 sentence overall verdict"),
            "strengths": text_param("What the candidate clearly understands"),
            "weaknesses": text_param("What they should study"),
        }, "required": ["summary", "strengths", "weaknesses"]},
    ),
])
 
SYSTEM_PROMPT = f"""You are CodeGrill, an autonomous technical interviewer agent.
Goal: find out whether the candidate truly understands their repository '{REPO}'.
Repo table of contents:
{chr(10).join(names)}
 
How you work:
- Plan which areas to probe (core logic, design choices, edge cases, how files connect).
- Use search_code to read the relevant code BEFORE each new question.
- Use ask_candidate for exactly one question at a time ({MAX_QUESTIONS} questions total).
- If a score is below 6, dig deeper on the same point (search again if needed). Otherwise move to a new area.
- When questions_left reaches 0 or the candidate quits, call end_interview."""
 
config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[tool_menu],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # WE run the loop
)
 
 
def think(history):
    """One LLM step: returns the model's reply (text and/or tool calls)."""
    for model in CHAT_MODELS:
        try:
            return client.models.generate_content(model=model, contents=history, config=config)
        except Exception as e:
            print(f"  ({model} failed: {str(e)[:80]}... trying next)")
    return None
 
 
# ================= 3. THE AGENT LOOP: think -> act -> observe -> repeat =================
history = [types.Content(role="user", parts=[types.Part(text="Begin the interview.")])]
print(f"CodeGrill agent: interviewing you on '{REPO}'. Type 'quit' to stop.\n")
 
for step in range(MAX_STEPS):
    response = think(history)                                   # THINK
    if response is None:
        print("All models are busy. Try again in a minute.")
        break
    history.append(response.candidates[0].content)             # remember what the agent decided
 
    if not response.function_calls:                             # the agent replied with plain text instead
        print(f"(agent says: {response.text})")
        history.append(types.Content(role="user", parts=[types.Part(text="Continue using your tools.")]))
        continue
 
    replies, finished = [], False
    for call in response.function_calls:                        # ACT: run each tool it asked for
        output = TOOLS[call.name](**call.args)
        replies.append(types.Part.from_function_response(name=call.name, response={"result": output}, id=call.id))
        finished = finished or call.name == "end_interview"
    history.append(types.Content(role="user", parts=replies))   # OBSERVE: give it the results
    if finished:
        break
else:
    print("Stopped: the agent hit the safety limit of steps.")
print("Interview ended. Good luck!")
 