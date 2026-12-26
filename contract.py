"""Single extraction contract used to build the prompt and check the reply."""
import json

CONTRACT = {
    "reasoning": "string (one sentence)",
    "customer_name": "string or null",
    "product": "string or null",
    "issue_type": "one of billing, technical, cancellation, other",
    "urgency": "one of urgent, normal, low",
    "refund_requested": "boolean",
    "amount_inr": "number or null (a boolean is not a number)",
}


def allowed_values(field):
    rule = CONTRACT[field]
    if rule.startswith("one of "):
        return [item.strip() for item in rule[len("one of "):].split(",")]
    return None


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(CONTRACT, indent=2),
    ]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("parse: invalid JSON") from exc
    if not isinstance(obj, dict):
        raise ValueError("parse: not a JSON object")
    return obj


def check(result):
    problems = []
    for field, rule in CONTRACT.items():
        if field not in result:
            problems.append("%s: missing key" % field)
            continue
        value = result[field]
        allowed = allowed_values(field)
        if allowed is not None:
            if not isinstance(value, str) or value not in allowed:
                problems.append("%s: must be one of %s" % (field, ", ".join(allowed)))
        elif rule == "boolean":
            if not isinstance(value, bool):
                problems.append("%s: must be boolean" % field)
        elif rule == "number or null (a boolean is not a number)":
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                problems.append("%s: must be number or null" % field)
        elif rule == "string (one sentence)":
            if not isinstance(value, str):
                problems.append("%s: must be string" % field)
        elif rule == "string or null":
            if value is not None and not isinstance(value, str):
                problems.append("%s: must be string or null" % field)
    return problems
