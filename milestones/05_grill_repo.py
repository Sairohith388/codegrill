"""Step 2 of RAG: interview the candidate about a whole repo, retrieving the relevant code before every turn."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # so 'common' can be found
import random
import sys
import chromadb
from google.genai import types
from common import Grade, ask_llm, embed
 
if len(sys.argv) < 2:
    print("Usage: python milestones/05_grill_repo.py <repo_name>   (run index_repo.py first)")
    sys.exit(1)
collection = chromadb.PersistentClient(path="vector_db").get_collection(sys.argv[1])
everything = collection.get()                       # all chunk names, for the "table of contents"
names = [m["name"] for m in everything["metadatas"]]
 
INTERVIEWER_PROMPT = f"""You are CodeGrill, a strict but fair technical interviewer.
The candidate says they built the repository '{sys.argv[1]}'. Find out if they truly understand it.
Table of contents of the repo (file:function):
{chr(10).join(names)}
 
- Each turn you receive RELEVANT CODE retrieved from the repo. Base your question on that code.
- Ask exactly ONE question at a time. Mix: what it does, why it's designed this way, edge cases, how parts connect.
- You also get a private grader note. If the score is below 6, follow up on the same point; otherwise move on.
- Keep each message under 80 words. Never reveal the answer."""
 
JUDGE_PROMPT = """You are a strict grader for a coding interview. Grade ONE answer, ONLY against the code provided.
 9-10 = correct, precise, explains WHY | 6-8 = mostly correct | 3-5 = partly correct or vague | 0-2 = wrong"""
 
 
# ---------- RAG: Retrieve the most relevant chunks for a piece of text ----------
def retrieve(text, k=3):
    hits = collection.query(query_embeddings=[embed(text, is_query=True)], n_results=k)
    return [
        f"--- {meta['name']} (line {meta['line']}) ---\n{doc}"
        for doc, meta in zip(hits["documents"][0], hits["metadatas"][0])
    ]
 
 
def add(history, role, text):
    history.append(types.Content(role=role, parts=[types.Part(text=text)]))
 
 
history, results = [], []
start = random.choice(everything["documents"])     # start the interview from a random piece of code
context = retrieve(start)
add(history, "user", "RELEVANT CODE:\n" + "\n\n".join(context) + "\n\nI'm ready. Ask your first question.")
print(f"CodeGrill: interviewing you on '{sys.argv[1]}' ({len(names)} chunks indexed). Type 'quit' to stop.\n")
 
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
 
    # Augment: fetch code related to this question + answer, and show it to BOTH the judge and interviewer.
    context = retrieve(question + "\n" + answer)
    shown = ", ".join(c.splitlines()[0].strip("- ") for c in context)
    print(f"  (retrieved: {shown})")
 
    grade = ask_llm(
        "CODE:\n" + "\n\n".join(context) + f"\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}",
        JUDGE_PROMPT, schema=Grade,
    )
    if grade:
        results.append((question, grade))
        print(f"  [Score {grade.score}/10, {grade.verdict}] {grade.reason}")
        note = f"(Private grader note: {grade.score}/10. {grade.reason})"
    else:
        note = "(Grader unavailable.)"
    add(history, "user", f"{answer}\n\n{note}\n\nRELEVANT CODE:\n" + "\n\n".join(context))
 
if results:
    print("\n" + "=" * 50 + "\nREPORT CARD\n" + "=" * 50)
    for i, (q, g) in enumerate(results, 1):
        print(f"\nQ{i}: {q.strip()[:100]}\n   Score: {g.score}/10 ({g.verdict})")
        if g.missing:
            print(f"   To improve: {g.missing}")
    print(f"\nOverall: {sum(g.score for _, g in results) / len(results):.1f}/10")
print("Interview ended. Good luck!")
 