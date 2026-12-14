import csv
import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def connect_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_schema(con: sqlite3.Connection, schema_path: str = SCHEMA_PATH) -> None:
    with open(schema_path, encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")


def load_clean_data(con: sqlite3.Connection) -> None:
    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype={"subscriber_id": str, "phone": str, "signup_date": str, "cancellation_reason": str},
        keep_default_na=False,
    )
    agents = pd.read_csv("data/agents.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    with con:
        con.execute("DELETE FROM monthly_usage")
        con.execute("DELETE FROM tickets")
        con.execute("DELETE FROM subscribers")
        con.execute("DELETE FROM agents")
        con.execute("DELETE FROM plans")

        con.executemany(
            """
            INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
            VALUES (?, ?, ?, ?, ?)
            """,
            plans[["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]].itertuples(
                index=False, name=None
            ),
        )

        subs_rows = []
        for row in subs.itertuples(index=False):
            autopay_int = 1 if str(row.autopay).strip().lower() in ("1", "yes", "true") else 0
            signup_val = row.signup_date if str(row.signup_date).strip() != "" else None
            cancel_val = row.cancellation_reason if str(row.cancellation_reason).strip() != "" else None
            subs_rows.append(
                (
                    row.subscriber_id,
                    row.name,
                    row.phone,
                    row.city,
                    row.plan_id,
                    row.contract,
                    int(row.tenure_months),
                    float(row.monthly_charges_inr),
                    int(row.support_calls_30d),
                    autopay_int,
                    signup_val,
                    cancel_val,
                    int(row.retention_offer_declined),
                    int(row.churned),
                    "India",
                )
            )

        con.executemany(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned, country
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            subs_rows,
        )

        con.executemany(
            """
            INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after)
            VALUES (?, ?, ?, ?, ?)
            """,
            agents[["agent_id", "agent_name", "city", "hours_before", "hours_after"]].itertuples(
                index=False, name=None
            ),
        )

        ticket_rows = []
        for row in tickets.itertuples(index=False):
            res_hrs = None if pd.isna(row.resolution_hours) else float(row.resolution_hours)
            ticket_rows.append(
                (
                    row.ticket_id,
                    row.subscriber_id,
                    row.created_at,
                    row.category,
                    row.channel,
                    row.priority,
                    row.city,
                    row.agent_id,
                    res_hrs,
                    row.text,
                )
            )

        con.executemany(
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ticket_rows,
        )

        con.executemany(
            """
            INSERT INTO monthly_usage (subscriber_id, month, data_gb)
            VALUES (?, ?, ?)
            """,
            usage[["subscriber_id", "month", "data_gb"]].itertuples(index=False, name=None),
        )


def write_db_counts(con: sqlite3.Connection, out_path: str = "outputs/db_counts.csv") -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    rows = []
    for tbl in tables:
        cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        rows.append({"table": tbl, "rows": cnt})

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["table", "rows"])
        writer.writeheader()
        writer.writerows(rows)


def run_constraint_tests(con: sqlite3.Connection, out_path: str = "outputs/constraint_tests.csv") -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    results = []

    def try_insert(name: str, sql: str, params: tuple) -> None:
        con.execute("SAVEPOINT sp_test")
        try:
            con.execute(sql, params)
            con.execute("ROLLBACK TO SAVEPOINT sp_test")
            con.execute("RELEASE SAVEPOINT sp_test")
            results.append({"test": name, "raised": "false", "message": ""})
        except sqlite3.IntegrityError as exc:
            con.execute("ROLLBACK TO SAVEPOINT sp_test")
            con.execute("RELEASE SAVEPOINT sp_test")
            results.append({"test": name, "raised": "true", "message": str(exc)})

    try_insert(
        "fk_unknown_plan",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d,
            autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("S9990", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 500.0, 0, 0, "2025-01-01", None, 0, 0),
    )

    try_insert(
        "pk_duplicate",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d,
            autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("S0001", "Dup User", "9000000002", "Delhi", "P01", "month-to-month", 12, 500.0, 0, 0, "2025-01-01", None, 0, 0),
    )

    try_insert(
        "unique_phone",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d,
            autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("S9991", "Phone Dup", existing_phone, "Delhi", "P01", "month-to-month", 12, 500.0, 0, 0, "2025-01-01", None, 0, 0),
    )

    try_insert(
        "not_null_name",
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d,
            autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("S9992", None, "9000000003", "Delhi", "P01", "month-to-month", 12, 500.0, 0, 0, "2025-01-01", None, 0, 0),
    )

    try_insert(
        "fk_unknown_subscriber",
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("T9999", "S9999", "2026-08-10T10:00:00", "billing", "app", "Low", "Delhi", "A01", 5.0, "Test ticket"),
    )

    # Defaults check: omit country and support_calls_30d, read back, then roll back
    con.execute("SAVEPOINT sp_defaults")
    con.execute(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, autopay, signup_date,
            cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("S9993", "Default Check", "9000000004", "Pune", "P01", "month-to-month", 6, 299.0, 1, "2026-04-01", None, 0, 0),
    )
    fetched = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = ?",
        ("S9993",),
    ).fetchone()
    con.execute("ROLLBACK TO SAVEPOINT sp_defaults")
    con.execute("RELEASE SAVEPOINT sp_defaults")

    results.append(
        {
            "test": "defaults",
            "raised": "false",
            "message": f"country={fetched[0]};support_calls_30d={fetched[1]}",
        }
    )

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test", "raised", "message"])
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    con = connect_db(DB_PATH)
    try:
        init_schema(con, SCHEMA_PATH)
        load_clean_data(con)
        write_db_counts(con, "outputs/db_counts.csv")
        run_constraint_tests(con, "outputs/constraint_tests.csv")
    finally:
        con.close()


if __name__ == "__main__":
    main()

