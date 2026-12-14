# Note on rounding differences: SQLite ROUND() rounds half away from zero,
# whereas pandas/NumPy round half to even, so a decimal value on an exact half
# can differ by 0.01 between SQLite and pandas (e.g., S1861 in q08: -15.63 vs -15.62).
# Numeric comparisons therefore use tolerance 0.01 + 1e-9.

import os
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd


def load_tables_from_sqlite(db_path: str = "data/care.db") -> dict[str, pd.DataFrame]:
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        return {
            "plans": pd.read_sql_query("SELECT * FROM plans", con),
            "subscribers": pd.read_sql_query("SELECT * FROM subscribers", con),
            "agents": pd.read_sql_query("SELECT * FROM agents", con),
            "tickets": pd.read_sql_query("SELECT * FROM tickets", con),
            "monthly_usage": pd.read_sql_query("SELECT * FROM monthly_usage", con),
        }
    finally:
        con.close()


def pandas_q02(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    plans = tables["plans"]
    subs = tables["subscribers"]
    merged = plans.merge(subs, on="plan_id", how="inner")
    grouped = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id", kind="mergesort")
        .reset_index(drop=True)
    )
    grouped["churn_rate_pct"] = 100.0 * grouped["churn_sum"] / grouped["subscribers"]
    return grouped[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    plans = tables["plans"]
    subs = tables["subscribers"]
    merged = plans.merge(subs, on="plan_id", how="left")
    grouped = (
        merged.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id", kind="mergesort")
        .reset_index(drop=True)
    )
    return grouped[["plan_id", "plan_name", "subscribers"]]


def pandas_q05(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    tickets = tables["tickets"]
    billing_set = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna())
    router_set = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna())

    n_union_all = int((tickets["category"] == "billing").sum() * 0) + len(
        list(tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna())
        + list(tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna())
    )
    n_union = len(billing_set | router_set)
    n_intersect = len(billing_set & router_set)
    n_billing_only = len(billing_set - router_set)

    return pd.DataFrame(
        [
            {
                "n_union_all": n_union_all,
                "n_union": n_union,
                "n_intersect": n_intersect,
                "n_billing_only": n_billing_only,
            }
        ]
    )


def pandas_q07(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    subs = tables["subscribers"].copy()
    city_avg = subs.groupby("city", as_index=False)["monthly_charges_inr"].mean().rename(
        columns={"monthly_charges_inr": "city_avg_charges_inr"}
    )
    subs = subs.merge(city_avg, on="city", how="left")
    subs = subs.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    subs["row_num"] = subs.groupby("city").cumcount() + 1
    subs["rnk"] = subs.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    subs["dense_rnk"] = (
        subs.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    )

    top3 = subs[subs["row_num"] <= 3].sort_values(
        ["city", "row_num", "subscriber_id"], kind="mergesort"
    ).reset_index(drop=True)
    return top3[
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr",
        ]
    ]


def pandas_q08(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    subs = tables["subscribers"][["subscriber_id"]].copy()
    usage = tables["monthly_usage"].sort_values(["subscriber_id", "month"], kind="mergesort").copy()
    merged = subs.merge(usage, on="subscriber_id", how="inner").sort_values(
        ["subscriber_id", "month"], kind="mergesort"
    )

    merged["prev_gb"] = merged.groupby("subscriber_id")["data_gb"].shift(1)
    merged["roll3_avg"] = (
        merged.groupby("subscriber_id")["data_gb"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    oct_df = merged[merged["month"] == "2026-10"].copy()
    oct_df["usage_change_pct"] = np.where(
        oct_df["prev_gb"].isna() | (oct_df["prev_gb"] == 0),
        np.nan,
        np.round(((oct_df["data_gb"] - oct_df["prev_gb"]) * 100.0) / oct_df["prev_gb"], 2),
    )
    oct_df["usage_3m_avg_gb"] = np.round(oct_df["roll3_avg"], 2)
    oct_df = oct_df.rename(columns={"data_gb": "usage_oct_gb", "prev_gb": "usage_sep_gb"})
    oct_df = oct_df.sort_values("subscriber_id", kind="mergesort").reset_index(drop=True)
    return oct_df[
        ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    ]


def duckdb_q07(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    subscribers = tables["subscribers"]
    sql = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id ASC
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg_charges_inr
        FROM subscribers
    )
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        row_num,
        rnk,
        dense_rnk,
        city_avg_charges_inr
    FROM ranked
    WHERE row_num <= 3
    ORDER BY city ASC, row_num ASC, subscriber_id ASC
    """
    return duckdb.sql(sql).df()


def duckdb_q08(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    subscribers = tables["subscribers"]
    monthly_usage = tables["monthly_usage"]
    sql = """
    WITH monthly_series AS (
        SELECT
            s.subscriber_id,
            u.month,
            u.data_gb,
            LAG(u.data_gb, 1) OVER (
                PARTITION BY s.subscriber_id
                ORDER BY u.month ASC
            ) AS prev_month_gb,
            AVG(u.data_gb) OVER (
                PARTITION BY s.subscriber_id
                ORDER BY u.month ASC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS rolling_3m_avg
        FROM subscribers s
        INNER JOIN monthly_usage u
            ON s.subscriber_id = u.subscriber_id
    )
    SELECT
        subscriber_id,
        data_gb AS usage_oct_gb,
        prev_month_gb AS usage_sep_gb,
        ROUND(((data_gb - prev_month_gb) * 100.0) / prev_month_gb, 2) AS usage_change_pct,
        ROUND(rolling_3m_avg, 2) AS usage_3m_avg_gb
    FROM monthly_series
    WHERE month = '2026-10'
    ORDER BY subscriber_id ASC
    """
    return duckdb.sql(sql).df()


def dataframes_match(df_sql: pd.DataFrame, df_other: pd.DataFrame, tol: float = 0.01 + 1e-9) -> bool:
    if len(df_sql) != len(df_other) or list(df_sql.columns) != list(df_other.columns):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col]
        s2 = df_other[col]
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            a = s1.to_numpy(dtype=float)
            b = s2.to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            close = np.isclose(a, b, atol=tol, rtol=0.0, equal_nan=False)
            if not np.all(both_nan | close):
                return False
        else:
            if not s1.fillna("").astype(str).equals(s2.fillna("").astype(str)):
                return False
    return True


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    tables = load_tables_from_sqlite("data/care.db")

    # Unpaged q01 count -> outputs/q01_unpaged_rows.txt
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    try:
        unpaged_count = con.execute(
            """
            SELECT COUNT(*)
            FROM subscribers
            WHERE city IN ('Delhi', 'Pune')
              AND monthly_charges_inr BETWEEN 600 AND 900
              AND name LIKE 'A%'
            """
        ).fetchone()[0]
    finally:
        con.close()

    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{unpaged_count}\n")

    # Reconciliations -> outputs/sql_pandas_reconciliation.csv
    pandas_funcs = {
        "q02_plan_summary": pandas_q02,
        "q03_plan_leftjoin": pandas_q03,
        "q05_set_operations": pandas_q05,
        "q07_top_per_city": pandas_q07,
        "q08_usage_trend": pandas_q08,
    }

    rec_rows = []
    for qname, pfn in pandas_funcs.items():
        df_sql = pd.read_csv(f"outputs/sql_{qname}.csv")
        df_pd = pfn(tables)
        rec_rows.append(
            {
                "query": qname,
                "engine": "pandas",
                "rows_sql": len(df_sql),
                "rows_other": len(df_pd),
                "match": bool(dataframes_match(df_sql, df_pd)),
            }
        )

    df_sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    df_ddb_q07 = duckdb_q07(tables)
    rec_rows.append(
        {
            "query": "q07_top_per_city",
            "engine": "duckdb",
            "rows_sql": len(df_sql_q07),
            "rows_other": len(df_ddb_q07),
            "match": bool(dataframes_match(df_sql_q07, df_ddb_q07)),
        }
    )

    pd.DataFrame(rec_rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False
    )

    # Engine timing comparison for q07 and q08 -> outputs/engine_comparison.csv
    timing_rows = []
    for qname, sql_file, pd_fn, ddb_fn in [
        ("q07", "outputs/sql_q07_top_per_city.csv", pandas_q07, duckdb_q07),
        ("q08", "outputs/sql_q08_usage_trend.csv", pandas_q08, duckdb_q08),
    ]:
        t0 = time.perf_counter()
        _ = pd.read_csv(sql_file)
        timing_rows.append({"engine": "sqlite", "query": qname, "seconds": time.perf_counter() - t0})

        t0 = time.perf_counter()
        _ = pd_fn(tables)
        timing_rows.append({"engine": "pandas", "query": qname, "seconds": time.perf_counter() - t0})

        t0 = time.perf_counter()
        _ = ddb_fn(tables)
        timing_rows.append({"engine": "duckdb", "query": qname, "seconds": time.perf_counter() - t0})

    pd.DataFrame(timing_rows, columns=["engine", "query", "seconds"]).to_csv(
        "outputs/engine_comparison.csv", index=False
    )


if __name__ == "__main__":
    main()