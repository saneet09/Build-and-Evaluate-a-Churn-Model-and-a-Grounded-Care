import csv
import json
import os
import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    ext_df = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    accepted = ext_df[ext_df["status"] == "accepted"].copy()

    tickets_df = pd.read_csv("data/clean/tickets.csv")
    scores_df = pd.read_csv("outputs/churn_scores.csv")
    features_df = pd.read_csv("outputs/subscriber_features.csv")

    merged = accepted.merge(
        tickets_df[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="left",
    )
    merged = merged.merge(
        scores_df[["subscriber_id", "churn_probability", "risk_band"]],
        on="subscriber_id",
        how="left",
    )

    merged["_urg_rank"] = merged["urgency"].map(URGENCY_ORDER).fillna(99)
    merged["_band_rank"] = merged["risk_band"].map(BAND_ORDER).fillna(99)

    urgency_only_df = (
        merged.sort_values(
            ["_urg_rank", "created_at", "ticket_id"],
            ascending=[True, True, True],
            kind="mergesort",
        )
        .head(25)
        .reset_index(drop=True)
    )

    risk_aware_df = (
        merged.sort_values(
            ["_urg_rank", "_band_rank", "created_at", "ticket_id"],
            ascending=[True, True, True, True],
            kind="mergesort",
        )
        .head(25)
        .reset_index(drop=True)
    )

    risk_aware_df[
        ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    ].to_csv("outputs/priority_queue.csv", index=False)

    churned_map = dict(zip(features_df["subscriber_id"], features_df["churned"].astype(int)))
    base_churn_rate = float(features_df["churned"].astype(int).mean())

    uo_subs = list(dict.fromkeys(urgency_only_df["subscriber_id"]))
    uo_churn_rate = float(sum(churned_map.get(s, 0) for s in uo_subs) / len(uo_subs)) if uo_subs else 0.0

    ra_subs = list(dict.fromkeys(risk_aware_df["subscriber_id"]))
    ra_churn_rate = float(sum(churned_map.get(s, 0) for s in ra_subs) / len(ra_subs)) if ra_subs else 0.0

    lift = float(ra_churn_rate / base_churn_rate) if base_churn_rate > 0 else 0.0
    uo_low_band_tickets = int((urgency_only_df["risk_band"] == "Low").sum())

    eval_payload = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": int(len(uo_subs)),
        "urgency_only_churn_rate": uo_churn_rate,
        "risk_aware_distinct_subscribers": int(len(ra_subs)),
        "risk_aware_churn_rate": ra_churn_rate,
        "risk_aware_lift": lift,
        "urgency_only_low_band_tickets": uo_low_band_tickets,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)


if __name__ == "__main__":
    main()