"""IFEval replay and official checking. No reference-answer string matching."""
import functools
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "benchmark-data/ifeval/instruction_following_eval/data/input_response_data_gpt4_20231107_145030.jsonl"
CHECKER_REVISION = "e6890f85757dd84e27ca6df2dd30651dafad28e0"


def get_evaluation(item):
    ev = item.get("evaluation")
    if not isinstance(ev, dict) or ev.get("type") != "instruction-following":
        raise ValueError("IFEval evaluation must have type instruction-following")
    if not isinstance(ev.get("prompt"), str) or not ev["prompt"].strip():
        raise ValueError("IFEval needs the original prompt")
    ids, kwargs = ev.get("instruction_id_list"), ev.get("kwargs")
    if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids)
            or not isinstance(kwargs, list) or len(ids) != len(kwargs)
            or not all(isinstance(k, dict) for k in kwargs)):
        raise ValueError("IFEval instruction IDs and kwargs must be nonempty aligned lists")
    if not isinstance(ev.get("key"), int) or isinstance(ev["key"], bool):
        raise ValueError("IFEval needs an integer key")
    return ev


def get_gold(item):
    get_evaluation(item)
    return None


def build_prompt(item):
    return get_evaluation(item)["prompt"]


def build_messages(item):
    if "messages" not in item:
        return [{"role": "user", "content": build_prompt(item)}]
    messages = item["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty chat list")
    for message in messages:
        if (not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Invalid IFEval chat message")
    if messages[-1] != {"role": "user", "content": build_prompt(item)}:
        raise ValueError("The last message must be the unchanged current IFEval prompt")
    return [dict(message) for message in messages]


def load_reference_responses():
    bank = {}
    for line in BANK.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if (not isinstance(row.get("prompt"), str) or not row["prompt"].strip()
                or not isinstance(row.get("response"), str) or not row["response"].strip()
                or row["prompt"] in bank):
            raise ValueError("Invalid or duplicate prompt in fixed IFEval response bank")
        bank[row["prompt"]] = row["response"]
    return bank


def prepare_items(data, history="reference"):
    if history not in {"reference", "none"}:
        raise ValueError("history must be reference or none")
    if not isinstance(data, dict) or data.get("benchmark") != "ifeval":
        raise ValueError("Expected generated IFEval sessions")
    system = data.get("system-prompt")
    if not isinstance(system, dict) or not isinstance(system.get("prompt-text"), str) or not system["prompt-text"].strip():
        raise ValueError("Missing system prompt text")
    sessions = data.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        raise ValueError("sessions must be a nonempty list")
    seen_sessions = set()
    for session in sessions:
        sid = session.get("session-id")
        if not isinstance(sid, str) or not sid or sid in seen_sessions:
            raise ValueError("session-id must be unique and nonempty")
        seen_sessions.add(sid)
        turns = session.get("turns")
        if not isinstance(turns, list) or not turns or session.get("turn-count") != len(turns):
            raise ValueError("turn-count must match nonempty turns")
        previous = [{"role":"system", "content":system["prompt-text"]}]
        seen_questions = set()
        for number, turn in enumerate(turns, 1):
            ev = get_evaluation(turn)
            qid = turn.get("question-id")
            if turn.get("turn") != number or not isinstance(qid, str) or not qid or qid in seen_questions:
                raise ValueError("Invalid or duplicate IFEval turn/question ID")
            seen_questions.add(qid)
            user = {"role":"user", "content":ev["prompt"]}
            yield {
                "item_id":f"{sid}__t{number:02d}__{qid}", "session_id":sid,
                "turn":number, "question_id":qid, "source_index":turn.get("source-index"),
                "system_prompt_size":system.get("system-prompt-size"),
                "history_policy":"recorded-gpt4" if history == "reference" else "none",
                "checker_revision":CHECKER_REVISION,
                "messages":[dict(m) for m in previous]+[user], "evaluation":dict(ev),
            }
            if history == "reference":
                response = turn.get("reference-response")
                if not isinstance(response, str) or not response.strip():
                    raise ValueError("Missing fixed IFEval history response")
                previous.extend([user, {"role":"assistant", "content":response}])


@functools.lru_cache(maxsize=1)
def _official():
    sys.path.insert(0, str(ROOT / "benchmark-data/ifeval"))
    try:
        from instruction_following_eval import evaluation_lib, instructions_util
        from langdetect import DetectorFactory
        # Fail before inference if the image lacks its offline tokenizer resources.
        instructions_util.count_sentences("Resource check.")
    except (ImportError, LookupError) as error:
        raise RuntimeError("IFEval dependencies/resources missing; rebuild aos-benchmark:2.0") from error
    DetectorFactory.seed = 0
    return evaluation_lib


def validate_environment():
    _official()


def evaluate(item, model_answer):
    ev = get_evaluation(item)
    if not isinstance(model_answer, str):
        raise ValueError("IFEval response must be text")
    evaluation_lib = _official()
    example = evaluation_lib.InputExample(key=ev["key"], prompt=ev["prompt"],
        instruction_id_list=ev["instruction_id_list"], kwargs=ev["kwargs"])
    state = random.getstate()
    try:
        random.seed(ev["key"])
        strict = evaluation_lib.test_instruction_following_strict(example, {ev["prompt"]:model_answer})
        random.seed(ev["key"])
        loose = evaluation_lib.test_instruction_following_loose(example, {ev["prompt"]:model_answer})
    finally:
        random.setstate(state)
    return {
        "extracted_answer":"", "correct":bool(strict.follow_all_instructions),
        "instruction_id_list":ev["instruction_id_list"],
        "strict_prompt":bool(strict.follow_all_instructions),
        "loose_prompt":bool(loose.follow_all_instructions),
        "strict_instructions":[bool(v) for v in strict.follow_instruction_list],
        "loose_instructions":[bool(v) for v in loose.follow_instruction_list],
    }


def summarize_evaluations(rows):
    details = [json.loads(row["evaluation_details"]) for row in rows
               if not row["error"] and not row["evaluation_error"] and row.get("evaluation_details")]
    count = len(details)
    instructions = sum(len(d["instruction_id_list"]) for d in details)
    return {
        "strict_prompt_accuracy":sum(d["strict_prompt"] for d in details)/count if count else None,
        "loose_prompt_accuracy":sum(d["loose_prompt"] for d in details)/count if count else None,
        "strict_instruction_accuracy":sum(sum(d["strict_instructions"]) for d in details)/instructions if instructions else None,
        "loose_instruction_accuracy":sum(sum(d["loose_instructions"]) for d in details)/instructions if instructions else None,
        "scored_prompts":count, "scored_instructions":instructions,
        "checker_revision":CHECKER_REVISION,
    }
