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

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(val):
    if val is None:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    return str(val).strip() in MISSING_TOKENS


def safe_int(val):
    try:
        s = str(val).strip()
        if "." in s:
            f = float(s)
            if not f.is_integer():
                return None, False
            return int(f), True
        return int(s), True
    except (ValueError, TypeError):
        return None, False


def safe_float(val):
    try:
        f = float(str(val).strip())
        if pd.isna(f):
            return None, False
        return f, True
    except (ValueError, TypeError):
        return None, False


def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)

        if is_missing(raw_val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type", "str")
        if expected_type == "int":
            val, ok = safe_int(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            val, ok = safe_float(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        else:
            val = str(raw_val)

        if "min" in rules and val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def run_validation(records, stage, schema=SCHEMA):
    counts = {}
    rows_with_any = 0
    for rec in records:
        v = validate_record(rec, schema)
        if v:
            rows_with_any += 1
            for field, rule in v:
                counts[(field, rule)] = counts.get((field, rule), 0) + 1

    rows = []
    for (field, rule), n in sorted(counts.items()):
        rows.append({"stage": stage, "field": field, "rule": rule, "violations": n})
    rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return rows