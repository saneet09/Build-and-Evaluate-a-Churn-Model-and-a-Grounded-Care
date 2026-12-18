import csv
import hashlib
import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE_TYPE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int = 2) -> dict:
    feedback = ""
    total_prompt_chars = 0
    last_failure_reason = ""
    last_parsed: dict | None = None

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except ValueError as exc:
            last_failure_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(obj)
        if problems:
            last_failure_reason = "validation"
            feedback = f"Your previous response was invalid: {', '.join(problems)}"
            continue

        last_parsed = obj
        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": obj["issue_type"],
            "urgency": obj["urgency"],
            "prompt_chars": total_prompt_chars,
            "parsed": last_parsed,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
        "parsed": None,
    }


def _clean_subscribers_sha256(path: str = "data/clean/subscribers.csv") -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    #extract 300 tickets
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id", kind="mergesort").head(300)

    chars_before = sum(len(str(t)) for t in tickets["text"])
    cleaned_texts = [clean_for_prompt(str(t)) for t in tickets["text"]]
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = ((chars_before - chars_after) / chars_before * 100.0) if chars_before > 0 else 0.0

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": int(chars_before),
                "chars_after": int(chars_after),
                "reduction_pct": float(reduction_pct),
            },
            f,
            indent=2,
        )

    tradeoff_rows = []
    results_for_2: list[dict] = []

    for max_att in [1, 2, 3]:
        accepted_cnt = 0
        rejected_cnt = 0
        total_attempts = 0
        total_chars = 0
        run_results = []

        for (_, row), ctext in zip(tickets.iterrows(), cleaned_texts):
            res = extract(str(row["ticket_id"]), ctext, max_attempts=max_att)
            total_attempts += res["attempts"]
            total_chars += res["prompt_chars"]
            if res["status"] == "accepted":
                accepted_cnt += 1
            else:
                rejected_cnt += 1
            run_results.append(
                {
                    "ticket_id": res["ticket_id"],
                    "status": res["status"],
                    "attempts": res["attempts"],
                    "failure_reason": res["failure_reason"],
                    "issue_type": res["issue_type"],
                    "urgency": res["urgency"],
                }
            )

        if max_att == 2:
            results_for_2 = run_results

        tradeoff_rows.append(
            {
                "max_attempts": max_att,
                "accepted": accepted_cnt,
                "rejected": rejected_cnt,
                "mean_attempts": total_attempts / 300.0,
                "prompt_chars": total_chars,
            }
        )

    with open("outputs/extraction_tradeoff.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    with open("outputs/extraction_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
        )
        writer.writeheader()
        writer.writerows(results_for_2)

    cat_by_id = dict(zip(tickets["ticket_id"], tickets["category"]))
    accepted_2 = [r for r in results_for_2 if r["status"] == "accepted"]
    agreements = 0
    for r in accepted_2:
        expected_issue = CATEGORY_TO_ISSUE_TYPE.get(str(cat_by_id[r["ticket_id"]]), "other")
        if r["issue_type"] == expected_issue:
            agreements += 1

    agreement_rate = (agreements / len(accepted_2)) if accepted_2 else 0.0
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accepted": len(accepted_2),
                "issue_type_agreement": float(agreement_rate),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()