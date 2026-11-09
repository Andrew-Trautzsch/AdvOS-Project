"""HumanEval completion prompts and fixed-history replay; no code execution.

Functional grading is deferred to scripts/grade_humaneval.py. Chat prompting,
fixed histories, and completion extraction are adaptations of original HumanEval.
"""
import keyword
import re


INSTRUCTION = (
    "Complete the Python code below. Return only the code to append to this prefix,"
    " preserving the indentation needed inside the function. Do not repeat the"
    " prefix, include Markdown fences, or add explanations. Solve this question"
    " independently of earlier questions.\n\n```python\n"
)
FENCED = re.compile(r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*", re.DOTALL)


def extract_completion(text):
    """Preserve indentation. Accept plain code or one entire fenced code block."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty code completion")
    match = FENCED.fullmatch(text)
    completion = match.group(1) if match else text
    if "```" in completion:
        raise ValueError("Expected plain code or one code block without surrounding prose")
    if not completion.strip():
        raise ValueError("Empty code completion")
    return completion + ("\n" if not completion.endswith("\n") else "")


def get_evaluation(item):
    ev = item.get("evaluation")
    if not isinstance(ev, dict) or ev.get("type") != "python-tests":
        raise ValueError("HumanEval evaluation must have type python-tests")
    for key in ("task_id", "prompt", "canonical_solution", "test", "entry_point"):
        if not isinstance(ev.get(key), str) or not ev[key].strip():
            raise ValueError(f"HumanEval evaluation needs nonempty {key}")
    if not ev["entry_point"].isidentifier() or keyword.iskeyword(ev["entry_point"]):
        raise ValueError("Invalid HumanEval entry point")
    return ev


def get_gold(item):
    return get_evaluation(item)["canonical_solution"]


def evaluate(item, model_answer):
    # The regular client must never execute code or report textual matches as passes.
    get_evaluation(item)
    return {"extracted_answer": "", "correct": ""}


def build_prompt(item):
    ev = get_evaluation(item)
    prefix = ev["prompt"]
    return INSTRUCTION + prefix + ("\n" if not prefix.endswith("\n") else "") + "```"


def build_messages(item):
    if "messages" not in item:
        return [{"role": "user", "content": build_prompt(item)}]
    messages = item["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty chat list")
    for message in messages:
        if (not isinstance(message, dict)
                or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()):
            raise ValueError("Invalid HumanEval chat message")
    if messages[-1]["role"] != "user":
        raise ValueError("The final message must be the current question")
    return [dict(message) for message in messages]


def prepare_items(data, history="reference"):
    if history not in {"reference", "none"}:
        raise ValueError("history must be reference or none")
    if not isinstance(data, dict) or data.get("benchmark") != "humaneval":
        raise ValueError("Expected generated HumanEval sessions")
    system = data.get("system-prompt")
    text = system.get("prompt-text") if isinstance(system, dict) else system
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing system prompt text")
    size = system.get("system-prompt-size", "unspecified") if isinstance(system, dict) else "unspecified"
    sessions = data.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        raise ValueError("sessions must be a nonempty list")
    seen_sessions = set()
    for session in sessions:
        if not isinstance(session, dict):
            raise ValueError("Each session must be an object")
        sid = session.get("session-id")
        if not isinstance(sid, str) or not sid.strip() or sid in seen_sessions:
            raise ValueError("session-id must be unique and nonempty")
        seen_sessions.add(sid)
        turns = session.get("turns")
        if not isinstance(turns, list) or not turns or session.get("turn-count") != len(turns):
            raise ValueError(f"{sid}: turn-count must match nonempty turns")
        previous = [{"role": "system", "content": text}]
        seen_questions = set()
        for number, turn in enumerate(turns, 1):
            if not isinstance(turn, dict) or turn.get("turn") != number:
                raise ValueError(f"{sid}: turns must be consecutive from 1")
            qid = turn.get("question-id")
            if not isinstance(qid, str) or not qid.strip() or qid in seen_questions:
                raise ValueError(f"{sid}: question-id must be unique within the session")
            seen_questions.add(qid)
            ev = get_evaluation(turn)
            user = {"role": "user", "content": build_prompt(turn)}
            yield {
                "item_id": f"{sid}__t{number:02d}__{qid}",
                "session_id": sid, "turn": number, "question_id": qid,
                "task_id": ev["task_id"], "source_index": turn.get("source-index"),
                "system_prompt_size": size, "history_policy": history,
                "messages": [dict(message) for message in previous] + [user],
                "evaluation": dict(ev),
            }
            if history == "reference":
                previous.extend([user, {"role": "assistant", "content": ev["canonical_solution"]}])
