"""The CodeGrill agent as a reusable class, so a WEB server can drive it (one object per interview).

Same think -> act -> observe loop as agent.py, with one difference: when the agent wants to
ask the candidate something, we PAUSE the loop and return the question to the browser.
When the answer arrives, we RESUME from exactly where we stopped.
"""
import chromadb
from google.genai import types
from common import CHAT_MODELS, client, embed, judge

MAX_QUESTIONS = 5
MAX_STEPS = 40

TOOL_MENU = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="search_code",
        description="Search the candidate's repo by meaning. Returns the 3 most relevant code chunks. "
                    "ALWAYS search before asking about something, so your questions match the real code.",
        parameters={"type": "OBJECT", "properties": {"query": {"type": "STRING"}}, "required": ["query"]},
    ),
    types.FunctionDeclaration(
        name="ask_candidate",
        description="Ask the candidate ONE interview question (under 80 words). Returns their answer and a grade.",
        parameters={"type": "OBJECT", "properties": {"question": {"type": "STRING"}}, "required": ["question"]},
    ),
    types.FunctionDeclaration(
        name="end_interview",
        description="Finish with a final assessment. Call when questions_left is 0 or the candidate quits.",
        parameters={"type": "OBJECT", "properties": {
            "summary": {"type": "STRING"}, "strengths": {"type": "STRING"}, "weaknesses": {"type": "STRING"},
        }, "required": ["summary", "strengths", "weaknesses"]},
    ),
])


class InterviewSession:
    def __init__(self, repo):
        self.repo = repo
        self.collection = chromadb.PersistentClient(path="vector_db").get_collection(repo)
        names = [m["name"] for m in self.collection.get()["metadatas"]]
        self.config = types.GenerateContentConfig(
            system_instruction=f"""You are CodeGrill, an autonomous technical interviewer agent.
Goal: find out whether the candidate truly understands their repository '{repo}'.
Repo table of contents:
{chr(10).join(names)}
- Use search_code to read the relevant code BEFORE each new question.
- Use ask_candidate for exactly one question at a time ({MAX_QUESTIONS} questions total).
- If a score is below 6, dig deeper on the same point. Otherwise move to a new area.
- When questions_left reaches 0 or the candidate quits, call end_interview.""",
            tools=[TOOL_MENU],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        self.history = [types.Content(role="user", parts=[types.Part(text="Begin the interview.")])]
        self.last_code, self.results = [], []
        self.pending = None          # the ask_candidate call we're waiting to answer
        self.steps = 0
        self.report = None
        self.finished = False        # True once the candidate quits or all questions are done

    # ---------- tools ----------
    def search_code(self, query):
        hits = self.collection.query(query_embeddings=[embed(query, is_query=True)], n_results=3)
        self.last_code = [f"--- {m['name']} ---\n{d}" for d, m in zip(hits["documents"][0], hits["metadatas"][0])]
        self.events.append({"type": "search", "query": query, "found": [m["name"] for m in hits["metadatas"][0]]})
        return "\n\n".join(self.last_code)

    def end_interview(self, summary, strengths, weaknesses):
        scores = [g.score for _, g in self.results]
        self.report = {
            "summary": summary, "strengths": strengths, "weaknesses": weaknesses,
            "overall": round(sum(scores) / len(scores), 1) if scores else None,
            "questions": [{"question": q, "score": g.score, "verdict": g.verdict, "missing": g.missing}
                          for q, g in self.results],
        }
        self.events.append({"type": "report", **self.report})
        return {"status": "interview ended"}

    # ---------- the loop ----------
    def _think(self):
        for model in CHAT_MODELS:
            try:
                return client.models.generate_content(model=model, contents=self.history, config=self.config)
            except Exception as e:
                print(f"  ({model} failed: {str(e)[:80]}... trying next)")
        return None

    def _run(self):
        """Run think -> act -> observe until the agent asks a question or ends the interview."""
        finished_steps = 0
        while self.steps < MAX_STEPS and not self.report:
            self.steps += 1
            if self.finished:
                finished_steps += 1
                if finished_steps > 3:   # give the model 3 chances to call end_interview, then stop
                    break
            response = self._think()
            if response is None:
                self.events.append({"type": "error", "message": "All AI models are busy. Try again in a minute."})
                return
            self.history.append(response.candidates[0].content)
            calls = response.function_calls or []
            if not calls:
                self.history.append(types.Content(role="user", parts=[types.Part(text="Continue using your tools.")]))
                continue

            replies, ask = [], None
            for call in calls:
                if call.name == "ask_candidate" and ask is None:
                    ask = call                       # handle the question last, after the other tools
                    continue
                if call.name == "ask_candidate":     # it tried to ask two questions at once
                    output = {"error": "Ask only one question at a time."}
                else:
                    output = getattr(self, call.name)(**call.args)
                replies.append(types.Part.from_function_response(name=call.name, response={"result": output}, id=call.id))
            if ask and self.finished and not self.report:
                # The interview is over, but the model tried to ask another question. Refuse it.
                output = {"error": "The interview is over. Do not ask more questions. Call end_interview now."}
                replies.append(types.Part.from_function_response(name="ask_candidate", response={"result": output}, id=ask.id))
                ask = None
            if ask and not self.report:
                # PAUSE: remember this call, show the question, and wait for the browser.
                self.pending = (ask, replies)
                self.events.append({"type": "question", "text": ask.args["question"],
                                    "number": len(self.results) + 1, "total": MAX_QUESTIONS})
                return
            self.history.append(types.Content(role="user", parts=replies))
        if not self.report:
            if self.finished:   # guardrail: the model never wrapped up, so we write the report ourselves
                self.end_interview("Interview finished.", "See the question breakdown.", "See the question breakdown.")
            else:
                self.events.append({"type": "error", "message": "The agent hit its safety limit of steps."})

    # ---------- public API used by the web server ----------
    def start(self):
        self.events = []
        self._run()
        return self.events

    def answer(self, text):
        self.events = []
        call, replies = self.pending
        self.pending = None
        question = call.args["question"]
        if text.strip().lower() == "quit":
            self.finished = True
            result = {"answer": "(candidate ended the interview)", "instruction": "Call end_interview now."}
        else:
            grade = judge("\n\n".join(self.last_code), question, text)
            if grade:
                self.results.append((question, grade))
                self.events.append({"type": "grade", "score": grade.score, "verdict": grade.verdict,
                                    "reason": grade.reason})
                left = MAX_QUESTIONS - len(self.results)
                result = {"answer": text, "score": grade.score, "grader_reason": grade.reason, "questions_left": left}
                if left <= 0:
                    self.finished = True
                    result["instruction"] = "That was the last question. Call end_interview now."
            else:
                result = {"answer": text, "grade": "unavailable"}
        replies.append(types.Part.from_function_response(name="ask_candidate", response={"result": result}, id=call.id))
        self.history.append(types.Content(role="user", parts=replies))
        self._run()
        return self.events
