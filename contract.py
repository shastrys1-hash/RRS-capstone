import json

CONTRACT = {
    "reasoning": {"type": "string", "rule": "string (one sentence)"},
    "customer_name": {"type": ["string", "null"], "rule": "string or null"},
    "product": {"type": ["string", "null"], "rule": "string or null"},
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "boolean", "rule": "boolean"},
    "amount_inr": {
        "type": ["number", "null"],
        "rule": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    contract_spec = {k: v["rule"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(contract_spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("Response must be a string")
    stripped = raw.strip()
    if stripped.startswith("```"):
        raise ValueError("Code fences are not allowed")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON must be an object")
    return obj


def _matches_type(val, spec: dict) -> bool:
    t = spec["type"]
    if t == "string":
        return isinstance(val, str)
    if t == "boolean":
        return isinstance(val, bool)
    if t == "enum":
        return isinstance(val, str) and val in spec["allowed"]
    if isinstance(t, list):
        for sub in t:
            if sub == "null" and val is None:
                return True
            if sub == "string" and isinstance(val, str):
                return True
            if sub == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
                return True
        return False
    return False


def check(result: dict) -> list[str]:
    if not isinstance(result, dict):
        return ["Result is not a JSON object"]
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"Missing key: {key}")
            continue
        val = result[key]
        if not _matches_type(val, spec):
            if spec["type"] == "enum":
                problems.append(
                    f"Invalid value for {key}: {val!r} (expected one of {spec['allowed']})"
                )
            else:
                problems.append(f"Invalid type for {key}: expected {spec['rule']}")
    extra_keys = [k for k in result if k not in CONTRACT]
    for k in extra_keys:
        problems.append(f"Unexpected key: {k}")
    return problems