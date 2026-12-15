"""GSM8K scoring and RQ3 session replay for the common benchmark client."""

import argparse
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


NUMBER_PATTERN = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
FINAL_PATTERN = re.compile(r"FINAL:\s*(" + NUMBER_PATTERN.pattern + r")", re.IGNORECASE)
ANSWER_INSTRUCTION = (
    "\n\nSolve step by step. After reasoning, write exactly one final line in this format:"
    "\nFINAL: <number>\nDo not write anything after the FINAL line."
)


def normalize_number(value):
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not NUMBER_PATTERN.fullmatch(text):
        return None
    try:
        number = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    if number == 0:
        return "0"
    normalized = format(number, "f")
    return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized


def extract_number(text):
    """Accept only a numeric FINAL line at the end of the normal response."""
    if not isinstance(text, str) or not text.strip():
        return None
    match = FINAL_PATTERN.fullmatch(text.strip().splitlines()[-1].strip())
    return normalize_number(match.group(1)) if match else None


def build_prompt(item):
    # Preserve existing preformatted smoke-test prompts.
    if isinstance(item.get("prompt"), str) and item["prompt"].strip():
        return item["prompt"]
    for key in ("prompt-text", "question"):
        if isinstance(item.get(key), str) and item[key].strip():
            return item[key] + ANSWER_INSTRUCTION
    raise ValueError("GSM8K item needs prompt, prompt-text, or question text")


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
        raise ValueError("The last message must be the user question being evaluated")
    return [dict(message) for message in messages]


def _system_text(system_prompt):
    if isinstance(system_prompt, dict):
        system_prompt = system_prompt.get("prompt-text")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system-prompt must contain nonempty prompt-text")
    return system_prompt


def build_messages(item):
    if "messages" in item:
        return _messages(item["messages"])
    messages = []
    system_prompt = item.get("system-prompt", item.get("system_prompt"))
    if system_prompt is not None:
        messages.append({"role": "system", "content": _system_text(system_prompt)})
    history = item.get("history", [])
    if not isinstance(history, list):
        raise ValueError("history must be a chat list")
    messages.extend(history)
    messages.append({"role": "user", "content": build_prompt(item)})
    return _messages(messages)


def get_gold(item):
    evaluation = item.get("evaluation")
    if evaluation is not None:
        if not isinstance(evaluation, dict) or evaluation.get("type") != "numeric-answer":
            raise ValueError("GSM8K evaluation must have type numeric-answer")
        value = evaluation.get("reference-answer")
    else:
        for key in ("gold_answer", "gold", "target", "answer"):
            if key in item:
                value = item[key]
                if key == "answer" and isinstance(value, str) and "####" in value:
                    value = value.rsplit("####", 1)[1]
                break
        else:
            raise ValueError("GSM8K item has no gold answer")
    gold = normalize_number(value)
    if gold is None:
        raise ValueError("GSM8K gold answer must be a valid numeric value")
    return gold


def evaluate(item, model_answer):
    extracted = extract_number(model_answer)
    gold = get_gold(item)
    return {"extracted_answer": extracted or "", "correct": extracted == gold}


def _reference_response(turn):
    gold = get_gold(turn)
    solution = turn["evaluation"].get("reference-solution", "")
    if not isinstance(solution, str):
        raise ValueError("reference-solution must be text")
    if "####" in solution:
        solution, final = solution.rsplit("####", 1)
        if normalize_number(final) != gold:
            raise ValueError("reference-solution disagrees with reference-answer")
    return (solution.rstrip() + "\n" if solution.strip() else "") + "FINAL: " + gold


def prepare_items(data, history="reference"):
    """Convert the prompts branch's session JSON to independent replay items.

    Earlier turns use fixed reference answers; the target answer is never put
    in its own messages. The common client can shuffle these items safely.
    This is controlled replay, not sequential model-generated conversation.
    """
    if history not in {"reference", "none"}:
        raise ValueError("history must be reference or none")
    if not isinstance(data, dict) or data.get("benchmark") != "gsm8k":
        raise ValueError("Expected generated GSM8K sessions JSON from the prompts branch")
    system_prompt = data.get("system-prompt")
    system_text = _system_text(system_prompt)
    size = (system_prompt.get("system-prompt-size", "unspecified")
            if isinstance(system_prompt, dict) else "unspecified")
    sessions = data.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        raise ValueError("sessions must be a nonempty list")
    seen_sessions = set()
    for session in sessions:
        if not isinstance(session, dict):
            raise ValueError("Each session must be an object")
        session_id = session.get("session-id")
        if not isinstance(session_id, str) or not session_id or session_id in seen_sessions:
            raise ValueError("session-id must be a unique nonempty string")
        seen_sessions.add(session_id)
        turns = session.get("turns")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"{session_id}: turns must be a nonempty list")
        if session.get("turn-count") != len(turns):
            raise ValueError(f"{session_id}: turn-count does not match turns")
        previous = [{"role": "system", "content": system_text}]
        seen_questions = set()
        for number, turn in enumerate(turns, 1):
            if not isinstance(turn, dict) or turn.get("turn") != number:
                raise ValueError(f"{session_id}: turns must be numbered consecutively from 1")
            question_id = turn.get("question-id")
            if not isinstance(question_id, str) or not question_id or question_id in seen_questions:
                raise ValueError(f"{session_id}: question-id must be unique within the session")
            seen_questions.add(question_id)
            get_gold(turn)
            user = {"role": "user", "content": build_prompt(turn)}
            item = {
                "item_id": f"{session_id}__t{number:02d}__{question_id}",
                "session_id": session_id,
                "turn": number,
                "question_id": question_id,
                "source_index": turn.get("source-index"),
                "system_prompt_size": size,
                "history_policy": history,
                "messages": [dict(message) for message in previous] + [user],
                "evaluation": dict(turn["evaluation"]),
            }
            yield item
            if history == "reference":
                previous.extend([user, {"role": "assistant", "content": _reference_response(turn)}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Convert generated session JSON to runner JSONL")
    prepare.add_argument("--input", required=True, help="Session JSON path, or - for stdin")
    prepare.add_argument("--output", default="-", help="New JSONL path, or - for stdout; never overwrites")
    prepare.add_argument("--history", choices=("reference", "none"), default="reference")
    args = parser.parse_args()
    try:
        if (args.input != "-" and args.output != "-"
                and Path(args.input).resolve() == Path(args.output).resolve()):
            raise ValueError("Output must not overwrite the input")
        if args.input == "-":
            data = json.load(sys.stdin)
        else:
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        items = list(prepare_items(data, args.history))
        lines = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
        if args.output == "-":
            sys.stdout.write(lines)
        else:
            with Path(args.output).open("x", encoding="utf-8") as output:
                output.write(lines)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(f"Prepared {len(items)} requests; history={args.history}", file=sys.stderr)


if __name__ == "__main__":
    main()
