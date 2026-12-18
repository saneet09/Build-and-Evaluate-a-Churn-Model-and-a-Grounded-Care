import json
from typing import Any

CONTRACT: dict[str, dict[str, Any]] = {
    "reasoning": {"type": "str_one_sentence", "required": True},
    "customer_name": {"type": "str_or_null", "required": True},
    "product": {"type": "str_or_null", "required": True},
    "issue_type": {
        "type": "str",
        "required": True,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "str",
        "required": True,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "bool", "required": True},
    "amount_inr": {"type": "num_or_null", "required": True},
}


def clean_for_prompt(text: str) -> str:
    return " ".join((text or "").replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    cleaned = clean_for_prompt(text)
    contract_json = json.dumps(CONTRACT, indent=2)
    parts = [
        "Write only valid JSON following this contract.",
        f"CONTRACT:\n{contract_json}",
    ]
    if feedback:
        parts.append(feedback.strip())
    parts.append(f"MESSAGE: {cleaned}")
    return "\n".join(parts)


def parse(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("Response must be a string")
    stripped = raw.strip()
    if stripped.startswith("```"):
        raise ValueError("Code fences are not allowed in JSON output")
    try:
        parsed = json.loads(stripped)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Top-level JSON value must be an object")
    return parsed


def _is_number_not_bool(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def check(result: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if not isinstance(result, dict):
        return ["result_not_dict"]

    for key, spec in CONTRACT.items():
        if spec.get("required", False) and key not in result:
            problems.append(f"missing_key:{key}")
            continue

        if key not in result:
            continue

        val = result[key]
        ctype = spec["type"]

        if ctype == "str_one_sentence":
            if not isinstance(val, str) or not val.strip():
                problems.append(f"invalid_type:{key}")
        elif ctype == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"invalid_type:{key}")
        elif ctype == "str":
            if not isinstance(val, str):
                problems.append(f"invalid_type:{key}")
            elif "allowed" in spec and val not in spec["allowed"]:
                problems.append(f"disallowed_value:{key}={val}")
        elif ctype == "bool":
            if not isinstance(val, bool):
                problems.append(f"invalid_type:{key}")
        elif ctype == "num_or_null":
            if val is not None and not _is_number_not_bool(val):
                problems.append(f"invalid_type:{key}")

    return problems