"""Schema and record validator: reports problems and never fixes them."""
import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def is_missing(value):
    if value is None:
        return True
    return str(value).strip() in MISSING


def safe_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def validate_record(record, schema):
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        kind = rules["type"]
        if kind == "int":
            converted = safe_int(value)
        elif kind == "float":
            converted = safe_float(value)
        else:
            converted = str(value).strip()
        if converted is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and converted < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def run_validation(raw_df, clean_df):
    rows = []
    for stage, frame in (("raw", raw_df), ("clean", clean_df)):
        counts = {}
        any_violation = 0
        for _, row in frame.iterrows():
            record = {field: row[field] if field in row.index else "" for field in SCHEMA}
            problems = validate_record(record, SCHEMA)
            if problems:
                any_violation += 1
            for pair in problems:
                counts[pair] = counts.get(pair, 0) + 1
        for (field, rule), count in sorted(counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": count})
        rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": any_violation})
    return pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])
