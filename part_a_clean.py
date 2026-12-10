import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import build_validation_report


DATA = Path("data")
CLEAN = DATA / "clean"
OUTPUTS = Path("outputs")

MISSING = ["", "NA", "null", "None"]

SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id",
    "contract", "tenure_months", "monthly_charges_inr",
    "support_calls_30d", "autopay", "signup_date",
    "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid"
]

TICKET_COLUMNS = [
    "ticket_id", "subscriber_id", "created_at", "category",
    "channel", "priority", "city", "agent_id",
    "resolution_hours", "text"
]


def read_subscribers():
    return pd.read_csv(
        DATA / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )


def is_missing(series):
    return series.astype(str).str.strip().isin(MISSING)


# --------------------------------------------------
# TASK 1: AUDIT RAW SUBSCRIBER DATA
# --------------------------------------------------

def audit_subscribers(df):

    plans = pd.read_csv(
        DATA / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_plans = set(plans["plan_id"])

    exact_duplicates = df.duplicated().sum()

    after_exact = df.drop_duplicates()

    key_duplicates = after_exact.duplicated(
        subset=["subscriber_id"]
    ).sum()

    tenure = pd.to_numeric(
        df["tenure_months"].replace(MISSING, np.nan),
        errors="coerce"
    )

    charges = pd.to_numeric(
        df["monthly_charges_inr"].replace(MISSING, np.nan),
        errors="coerce"
    )

    total = pd.to_numeric(
        df["total_billed_inr"].replace(MISSING, np.nan),
        errors="coerce"
    )

    valid_tenure = tenure.between(1, 72)
    valid_charges = charges > 0

    billing_mismatch = (
        valid_tenure
        & valid_charges
        & total.notna()
        & ((total - tenure * charges).abs() > 0.000001)
    )

    signup_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", int(exact_duplicates)),
        ("key_duplicate_rows_after_exact", int(key_duplicates)),
        ("missing_tenure_months",
         int(is_missing(df["tenure_months"]).sum())),
        ("missing_monthly_charges_inr",
         int(is_missing(df["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d",
         int(is_missing(df["support_calls_30d"]).sum())),
        ("missing_plan_id",
         int(is_missing(df["plan_id"]).sum())),
        ("contract_distinct_raw",
         int(df["contract"].nunique())),
        ("city_distinct_raw",
         int(df["city"].nunique())),
        ("tenure_out_of_range",
         int((tenure.notna() & ~valid_tenure).sum())),
        ("monthly_charges_not_positive",
         int((charges.notna() & ~valid_charges).sum())),
        ("billing_total_mismatch",
         int(billing_mismatch.sum())),
        ("unparseable_signup_date",
         int(signup_dates.isna().sum())),
        ("unknown_plan_id",
         int((~is_missing(df["plan_id"])
              & ~df["plan_id"].isin(valid_plans)).sum()))
    ]

    pd.DataFrame(
        checks,
        columns=["check", "value"]
    ).to_csv(OUTPUTS / "audit_report.csv", index=False)


# --------------------------------------------------
# TASK 2: CLEAN SUBSCRIBERS
# --------------------------------------------------

def clean_subscribers(raw):

    df = raw.copy()

    # 1. Trim whitespace and collapse repeated spaces.
    for col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # 2. Convert placeholders to missing values.
    for col in df.columns:
        if col == "cancellation_reason":
            df[col] = df[col].replace(
                {"NA": np.nan, "null": np.nan, "None": np.nan}
            )
        else:
            df[col] = df[col].replace(
                {"": np.nan, "NA": np.nan, "null": np.nan, "None": np.nan}
            )

    # 3. Normalize text fields.
    df["name"] = df["name"].fillna("").str.title()

    df["phone"] = (
        df["phone"].fillna("")
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"].fillna("")
        .str.lower()
        .str.replace(" ", "-", regex=False)
    )

    df["contract"] = df["contract"].replace({
        "mnth-to-month": "month-to-month"
    })

    df["city"] = df["city"].fillna("").str.title()

    # 4. Remove exact duplicates.
    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").copy()

    # Keep the latest subscriber record.
    # If last_updated ties, the later file row wins.
    df["_row_order"] = np.arange(len(df))

    stale_duplicates = int(
        df.duplicated("subscriber_id", keep="first").sum()
    )

    df = (
        df.sort_values(
            ["last_updated", "_row_order"],
            kind="stable"
        )
        .drop_duplicates("subscriber_id", keep="last")
        .sort_values("_row_order", kind="stable")
        .drop(columns="_row_order")
        .copy()
    )

    # 5. Reject missing or unknown plans.
    plans = pd.read_csv(
        DATA / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_plans = set(plans["plan_id"])

    missing_plan = df["plan_id"].isna()

    unknown_plan = (
        df["plan_id"].notna()
        & ~df["plan_id"].isin(valid_plans)
    )

    rejected_subscribers = []

    for _, row in df[missing_plan | unknown_plan].iterrows():

        reason = (
            "missing_plan_id"
            if pd.isna(row["plan_id"])
            else "unknown_plan_id"
        )

        rejected_subscribers.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": reason
        })

    df = df[~(missing_plan | unknown_plan)].copy()

    # 6. Convert numeric columns.
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Invalid tenure and charges become missing.
    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = np.nan

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = np.nan

    # 7. Create imputation flags before filling.
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr"].isna()
    )
    df["support_calls_30d_imputed"] = (
        df["support_calls_30d"].isna()
    )

    # Calculate medians using valid observations.
    tenure_median = df["tenure_months"].median()
    support_median = df["support_calls_30d"].median()

    plan_medians = (
        df.groupby("plan_id")["monthly_charges_inr"].median()
    )

    df["tenure_months"] = (
        df["tenure_months"]
        .fillna(tenure_median)
        .round()
        .astype(int)
    )

    df["support_calls_30d"] = (
        df["support_calls_30d"]
        .fillna(support_median)
        .round()
        .astype(int)
    )

    # Impute charges using the median for the same plan.
    missing_charge = df["monthly_charges_inr"].isna()

    df.loc[missing_charge, "monthly_charges_inr"] = (
        df.loc[missing_charge, "plan_id"]
        .map(plan_medians)
    )

    # 8. Parse signup dates.
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = (
        parsed_dates.dt.strftime("%Y-%m-%d")
        .fillna("")
    )

    # 9. Flag billing mismatch only when neither input was imputed.
    comparable = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )

    df["billing_mismatch"] = False

    df.loc[comparable, "billing_mismatch"] = (
        df.loc[comparable, "total_billed_inr"]
        != (
            df.loc[comparable, "tenure_months"]
            * df.loc[comparable, "monthly_charges_inr"]
        )
    )

    # Cancellation reason may legitimately be empty.
    df["cancellation_reason"] = (
        df["cancellation_reason"].fillna("")
    )

    # Preserve the required integer data types.
    for col in [
        "retention_offer_declined",
        "churned"
    ]:
        df[col] = df[col].fillna(0).astype(int)

    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].astype(int)

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].round(2)
    )

    df = df.sort_values("subscriber_id").reset_index(drop=True)

    counts = {
        "exact_duplicates_dropped": exact_duplicates,
        "stale_key_duplicates_dropped": stale_duplicates,
        "rejected_subscribers": len(rejected_subscribers),
        "imputed_tenure_months": int(
            df["tenure_months_imputed"].sum()
        ),
        "imputed_monthly_charges_inr": int(
            df["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            df["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(
            df["billing_mismatch"].sum()
        ),
        "signup_date_invalid_flagged": int(
            df["signup_date_invalid"].sum()
        )
    }

    return df[SUBSCRIBER_COLUMNS], counts, rejected_subscribers


# --------------------------------------------------
# TASK 3: CLEAN TICKETS AND MONTHLY USAGE
# --------------------------------------------------

def clean_other_data(subscribers, tickets):

    valid_ids = set(subscribers["subscriber_id"])
    rejected = []

    accepted_tickets = []

    for ticket in tickets:

        if ticket["subscriber_id"] not in valid_ids:

            rejected.append({
                "entity": "ticket",
                "record_id": ticket["ticket_id"],
                "reason": "orphan_subscriber"
            })

        else:
            accepted_tickets.append(ticket)

    ticket_df = pd.DataFrame(
        accepted_tickets,
        columns=TICKET_COLUMNS
    )

    if not ticket_df.empty:
        ticket_df["created_at"] = (
            pd.to_datetime(
                ticket_df["created_at"],
                errors="coerce"
            )
            .dt.strftime("%Y-%m-%dT%H:%M:%S")
        )

        ticket_df["resolution_hours"] = (
            ticket_df["resolution_hours"].fillna("")
        )

        ticket_df = ticket_df.sort_values(
            "ticket_id"
        ).reset_index(drop=True)

    usage = pd.read_csv(
        DATA / "monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    orphan_usage = usage[
        ~usage["subscriber_id"].isin(valid_ids)
    ]

    for _, row in orphan_usage.iterrows():

        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                f'{row["subscriber_id"]}|{row["month"]}'
            ),
            "reason": "orphan_subscriber"
        })

    usage = usage[
        usage["subscriber_id"].isin(valid_ids)
    ].copy()

    usage["data_gb"] = pd.to_numeric(
        usage["data_gb"],
        errors="coerce"
    )

    usage = usage.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    return ticket_df, usage, rejected


# --------------------------------------------------
# TASK 4: IMPUTATION EXPERIMENT
# --------------------------------------------------

def run_imputation_experiment(clean_df):

    raw = read_subscribers()

    # Determine which subscriber records had valid original charges.
    raw = raw.drop_duplicates(keep="first")

    raw["_order"] = np.arange(len(raw))

    raw = (
        raw.sort_values(
            ["last_updated", "_order"],
            kind="stable"
        )
        .drop_duplicates("subscriber_id", keep="last")
    )

    raw["monthly_charges_inr"] = pd.to_numeric(
        raw["monthly_charges_inr"],
        errors="coerce"
    )

    valid_ids = set(
        raw.loc[
            raw["monthly_charges_inr"].gt(0),
            "subscriber_id"
        ]
    )

    truth = (
        clean_df[
            clean_df["subscriber_id"].isin(valid_ids)
        ]
        .sort_values("subscriber_id")
        .copy()
    )

    values = truth["monthly_charges_inr"].to_numpy(dtype=float)
    plans = truth["plan_id"].to_numpy()

    rng = random.Random(7)
    selected = rng.sample(range(len(values)), 200)

    train_mask = np.ones(len(values), dtype=bool)
    train_mask[selected] = False

    train_values = values[train_mask]
    train_plans = plans[train_mask]

    test_values = values[selected]
    test_plans = plans[selected]

    mean_value = np.mean(train_values)
    median_value = np.median(train_values)

    plan_medians = {
        plan: np.median(train_values[train_plans == plan])
        for plan in np.unique(train_plans)
    }

    predictions = {
        "global_mean": np.full(200, mean_value),
        "global_median": np.full(200, median_value),
        "plan_median": np.array([
            plan_medians[plan] for plan in test_plans
        ])
    }

    results = []

    for strategy in [
        "global_mean",
        "global_median",
        "plan_median"
    ]:

        mae = np.mean(
            np.abs(test_values - predictions[strategy])
        )

        results.append({
            "strategy": strategy,
            "mae_inr": round(float(mae), 2)
        })

    pd.DataFrame(results).to_csv(
        OUTPUTS / "imputation_experiment.csv",
        index=False
    )


# --------------------------------------------------
# TASK 5: COMPLETE REPEATABLE PIPELINE
# --------------------------------------------------

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def run_one_pass():

    raw = read_subscribers()

    subscribers, counts, rejected_subscribers = (
        clean_subscribers(raw)
    )

    CLEAN.mkdir(parents=True, exist_ok=True)

    subscribers.to_csv(
        CLEAN / "subscribers.csv",
        index=False
    )

    tickets, ingest_stats = fetch_all(
        MockTicketAPI(),
        per_page=50,
        sleep=lambda seconds: None
    )

    ticket_df, usage_df, rejected_other = clean_other_data(
        subscribers,
        tickets
    )

    ticket_df.to_csv(
        CLEAN / "tickets.csv",
        index=False
    )

    usage_df.to_csv(
        CLEAN / "monthly_usage.csv",
        index=False
    )

    rejected = rejected_subscribers + rejected_other

    pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"]
    ).to_csv(
        OUTPUTS / "rejected_rows.csv",
        index=False
    )

    counts.update({
        "subscribers_out": len(subscribers),
        "tickets_out": len(ticket_df),
        "usage_rows_out": len(usage_df),
        "rejected_tickets": sum(
            x["entity"] == "ticket" for x in rejected_other
        ),
        "rejected_usage_rows": sum(
            x["entity"] == "monthly_usage" for x in rejected_other
        )
    })

    return subscribers, counts


def main():

    CLEAN.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)

    # Raw data audit.
    raw = read_subscribers()
    audit_subscribers(raw)

    # First complete cleaning run.
    clean_df, counts = run_one_pass()
    hash1 = sha256_file(CLEAN / "subscribers.csv")

    # Second complete run to verify reproducibility.
    clean_df, counts = run_one_pass()
    hash2 = sha256_file(CLEAN / "subscribers.csv")

    # Validate raw and cleaned records.
    raw_df = read_subscribers()

    clean_as_strings = pd.read_csv(
        CLEAN / "subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    validation = build_validation_report(
        raw_df,
        clean_as_strings
    )

    validation.to_csv(
        OUTPUTS / "validation_report.csv",
        index=False
    )

    # Compare the three imputation strategies.
    run_imputation_experiment(clean_df)

    counts["sha256_run1"] = hash1
    counts["sha256_run2"] = hash2

    with open(
        OUTPUTS / "clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(counts, file, indent=4)

    print("\nPART A COMPLETED")
    print(json.dumps(counts, indent=4))


if __name__ == "__main__":
    main()