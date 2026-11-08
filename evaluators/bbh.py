"""Adapted BBH exact-match scoring and fixed-reference multi-turn replay.

Require FINAL: <answer> on the last nonempty line. Normalize whitespace only;
case, punctuation, choice parentheses, and word order remain significant.
This is a custom chat/replay protocol, not the original BBH few-shot protocol.
"""

import re


ANSWER_INSTRUCTION = (
    "\n\nSolve the current question independently. Finish with exactly one final line:"
    "\nFINAL: <answer>\nUse the answer format requested by the question, including"
    " choice parentheses when applicable. Do not write anything after the FINAL line."
)
FINAL_PATTERN = re.compile(r"FINAL:\s*(.+)", re.IGNORECASE)


def normalize_answer(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("BBH answers must be nonempty strings")
    return " ".join(value.split())


def extract_answer(text):
    if not isinstance(text, str) or not text.strip():
        return None
    match = FINAL_PATTERN.fullmatch(text.strip().splitlines()[-1].strip())
    return normalize_answer(match.group(1)) if match else None


def get_gold(item):
    evaluation = item.get("evaluation")
    if evaluation is not None:
        if not isinstance(evaluation, dict) or evaluation.get("type") != "exact-match":
            raise ValueError("BBH evaluation must have type exact-match")
        return normalize_answer(evaluation.get("reference-answer"))
    for key in ("gold_answer", "target"):
        if key in item:
            return normalize_answer(item[key])
    raise ValueError("BBH item has no reference answer")


def evaluate(item, model_answer):
    answer = extract_answer(model_answer)
    return {"extracted_answer": answer or "", "correct": answer == get_gold(item)}


def build_prompt(item):
    if isinstance(item.get("prompt"), str) and item["prompt"].strip():
        return item["prompt"]
    for key in ("prompt-text", "input"):
        if isinstance(item.get(key), str) and item[key].strip():
            return item[key] + ANSWER_INSTRUCTION
    raise ValueError("BBH item needs prompt, prompt-text, or input text")


def _messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty chat list")
    for message in messages:
        if (not isinstance(message, dict)
                or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()):
            raise ValueError("Each message needs a chat role and nonempty text content")
    if messages[-1]["role"] != "user":
        raise ValueError("The last message must be the question being evaluated")
    return [dict(message) for message in messages]


def _system_text(value):
    text = value.get("prompt-text") if isinstance(value, dict) else value
    if not isinstance(text, str) or not text.strip():
        raise ValueError("system-prompt must contain nonempty prompt-text")
    return text


def build_messages(item):
    if "messages" in item:
        return _messages(item["messages"])
    messages = []
    system = item.get("system-prompt", item.get("system_prompt"))
    if system is not None:
        messages.append({"role": "system", "content": _system_text(system)})
    history = item.get("history", [])
    if not isinstance(history, list):
        raise ValueError("history must be a chat list")
    messages.extend(history)
    messages.append({"role": "user", "content": build_prompt(item)})
    return _messages(messages)


def prepare_items(data, history="reference"):
    if history not in {"reference", "none"}:
        raise ValueError("history must be reference or none")
    if not isinstance(data, dict) or data.get("benchmark") != "bbh":
        raise ValueError("Expected generated BBH session data")
    system = data.get("system-prompt")
    text = _system_text(system)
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
            task = turn.get("bbh-task")
            if not isinstance(task, str) or not task.strip():
                raise ValueError(f"{sid}: missing BBH task label")
            gold = get_gold(turn)
            user = {"role": "user", "content": build_prompt(turn)}
            yield {
                "item_id": f"{sid}__t{number:02d}__{qid}",
                "session_id": sid, "turn": number, "question_id": qid,
                "source_index": turn.get("source-index"), "bbh_task": task,
                "system_prompt_size": size, "history_policy": history,
                "messages": [dict(message) for message in previous] + [user],
                "evaluation": dict(turn["evaluation"]),
            }
            if history == "reference":
                previous.extend([user, {"role": "assistant", "content": "FINAL: " + gold}])
