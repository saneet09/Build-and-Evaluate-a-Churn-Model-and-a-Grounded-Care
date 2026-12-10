import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = ["", "NA", "null", "None"]
def safe_int(value):
    try:
        number = float(value)
        if not number.is_integer():
            return None
        return int(number)
    except:
        return None


def safe_float(value):
    try:
        return float(value)
    except:
        return None


def validate_record(record, schema=SCHEMA):
    violations = []

    for field in schema:
        rules = schema[field]

        if field in record and record[field] is not None:
            value = str(record[field]).strip()
        else:
            value = ""

        # Check if value is missing
        if value in MISSING:
            if rules.get("required") == True:
                violations.append((field, "required"))
            continue

        # Check data type
        if rules["type"] == "int":
            parsed = safe_int(value)
            if parsed is None:
                violations.append((field, "type"))
                continue
            checked_value = parsed
        elif rules["type"] == "float":
            parsed = safe_float(value)
            if parsed is None:
                violations.append((field, "type"))
                continue
            checked_value = parsed
        else:
            checked_value = value

        # Check minimum value
        if "min" in rules:
            if checked_value < rules["min"]:
                violations.append((field, "min"))

        # Check maximum value
        if "max" in rules:
            if checked_value > rules["max"]:
                violations.append((field, "max"))

        # Check allowed values
        if "allowed" in rules:
            if value not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations
def build_validation_report(raw_df, clean_df):
    report = []

    stages = [("raw", raw_df), ("clean", clean_df)]
    for stage, frame in stages:
        counts = {}
        rows_with_violations = 0

        records = frame.to_dict(orient="records")
        for record in records:
            errors = validate_record(record)

            if len(errors) > 0:
                rows_with_violations = rows_with_violations + 1

            for field, rule in errors:
                key = (field, rule)
                if key in counts:
                    counts[key] = counts[key] + 1
                else:
                    counts[key] = 1

        sorted_keys = sorted(counts.keys())
        for key in sorted_keys:
            field, rule = key
            count = counts[key]
            row = {
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": count,
            }
            report.append(row)

        summary_row = {
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violations,
        }
        report.append(summary_row)

    report_df = pd.DataFrame(report, columns=["stage", "field", "rule", "violations"])
    return report_df





if __name__ == "__main__":
    raw = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    clean = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    report = build_validation_report(raw, clean)

    report.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    print(report.to_string(index=False))