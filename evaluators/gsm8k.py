import re
from decimal import Decimal, InvalidOperation

NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
FINAL_PATTERN = re.compile(r"FINAL:\s*([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)


def build_prompt(item):
    if item.get("prompt"):
        return str(item["prompt"])
    if item.get("question"):
        return str(item["question"]) + "\n\nSolve step by step and end with FINAL: <number>."
    raise ValueError("GSM8K item must contain 'prompt' or 'question'.")


def get_gold(item):
    if "gold_answer" in item: return item["gold_answer"]
    if "gold" in item: return item["gold"]
    if "target" in item: return item["target"]
    if "answer" in item: return extract_number(str(item["answer"]))
    raise ValueError("GSM8K item contains no supported gold-answer field.")


def normalize_number(value):
    if value is None: return None
    matches = NUMBER_PATTERN.findall(str(value).strip())
    if not matches: return None
    number_text = matches[-1].replace(",", "")
    try: number = Decimal(number_text)
    except InvalidOperation: return None
    if number == 0: number = Decimal(0)
    normalized = format(number.normalize(), "f")
    if "." in normalized: normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def extract_number(text):
    if not text: return None
    final_matches = FINAL_PATTERN.findall(text)
    if final_matches: return normalize_number(final_matches[-1])
    all_numbers = NUMBER_PATTERN.findall(text)
    if not all_numbers: return None
    return normalize_number(all_numbers[-1])


def evaluate(item, model_answer):
    extracted = extract_number(model_answer)
    gold = normalize_number(get_gold(item))
    return {"extracted_answer": extracted or "", "correct": extracted is not None and gold is not None and extracted == gold}
