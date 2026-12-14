import json
import os
import numpy as np
import pandas as pd
from scipy import stats

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets(path: str = "data/clean/tickets.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    closed = df[df["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    return closed


def task1_descriptives_and_outliers(closed: pd.DataFrame, out_dir: str = "outputs") -> None:
    s = closed["resolution_hours"]
    n = int(len(s))
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": n},
        {"metric": "mean", "value": float(s.mean())},
        {"metric": "median", "value": float(s.median())},
        {"metric": "std_sample", "value": float(s.std(ddof=1))},
        {"metric": "std_population", "value": float(s.std(ddof=0))},
        {"metric": "skew", "value": float(s.skew())},
        {"metric": "q1", "value": q1},
        {"metric": "q3", "value": q3},
    ]
    pd.DataFrame(desc_rows, columns=["metric", "value"]).to_csv(
        os.path.join(out_dir, "descriptives.csv"), index=False
    )

    pop_std = float(s.std(ddof=0))
    pop_mean = float(s.mean())
    z_abs = np.abs((s.to_numpy(dtype=float) - pop_mean) / pop_std) if pop_std > 0 else np.zeros(n)

    outlier_rows = []
    for k in (1.0, 1.5, 3.0):
        upper = q3 + k * iqr
        cnt = int((s > upper).sum())
        outlier_rows.append({"method": "iqr", "parameter": k, "count": cnt})

    outlier_rows.append({"method": "z_score", "parameter": 3, "count": int((z_abs > 3.0).sum())})
    pd.DataFrame(outlier_rows, columns=["method", "parameter", "count"]).to_csv(
        os.path.join(out_dir, "outliers.csv"), index=False
    )


def _city_tvd(sample_df: pd.DataFrame, pop_df: pd.DataFrame) -> float:
    pop_shares = pop_df["city"].value_counts(normalize=True)
    samp_shares = sample_df["city"].value_counts(normalize=True)
    all_cities = pop_shares.index.union(samp_shares.index)
    diffs = np.abs(
        samp_shares.reindex(all_cities, fill_value=0.0).to_numpy(dtype=float)
        - pop_shares.reindex(all_cities, fill_value=0.0).to_numpy(dtype=float)
    )
    return float(0.5 * np.sum(diffs))


def task2_sampling_and_clt(closed: pd.DataFrame, out_dir: str = "outputs") -> None:
    pop_mean = float(closed["resolution_hours"].mean())

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"], kind="mergesort").head(400)

    sampling_rows = []
    for name, samp in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        sampling_rows.append(
            {
                "method": name,
                "n": int(len(samp)),
                "mean_error": float(abs(float(samp["resolution_hours"].mean()) - pop_mean)),
                "city_tvd": _city_tvd(samp, closed),
            }
        )
    pd.DataFrame(sampling_rows, columns=["method", "n", "mean_error", "city_tvd"]).to_csv(
        os.path.join(out_dir, "sampling.csv"), index=False
    )

    values = closed["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    sample_means = np.empty(500, dtype=float)
    for i in range(500):
        draw = rng.choice(values, size=50, replace=True)
        sample_means[i] = float(np.mean(draw))

    empirical_sd = float(np.std(sample_means, ddof=1))
    pop_sd = float(np.std(values, ddof=0))
    theoretical_se = float(pop_sd / np.sqrt(50.0))
    ratio = float(empirical_sd / theoretical_se) if theoretical_se > 0 else np.nan
    skew_of_means = float(pd.Series(sample_means).skew())
    skew_of_pop = float(pd.Series(values).skew())

    clt_payload = {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": theoretical_se,
        "ratio": ratio,
        "skew_of_means": skew_of_means,
        "skew_of_population": skew_of_pop,
    }
    with open(os.path.join(out_dir, "clt.json"), "w", encoding="utf-8") as f:
        json.dump(clt_payload, f, indent=2)


def task3_hypothesis_tests(closed: pd.DataFrame, agents_path: str = "data/agents.csv", out_dir: str = "outputs") -> None:
    alpha = 0.05
    rows = []

    # T1: one-sample t-test against H0 mean = 24
    x1 = closed["resolution_hours"].to_numpy(dtype=float)
    n1 = len(x1)
    m1 = float(np.mean(x1))
    s1 = float(np.std(x1, ddof=1))
    df1 = n1 - 1
    t1 = float((m1 - 24.0) / (s1 / np.sqrt(n1)))
    p1 = float(2.0 * stats.t.sf(abs(t1), df=df1))
    rows.append(
        {
            "test_id": "T1",
            "description": "One-sample t-test of mean resolution hours against 24",
            "statistic": t1,
            "df": df1,
            "p_value": p1,
            "decision": "reject_H0" if p1 < alpha else "fail_to_reject_H0",
        }
    )

    # T2: weekday vs weekend closed tickets using Welch SE and n1 + n2 - 2 df
    dt = pd.to_datetime(closed["created_at"])
    is_weekend = dt.dt.dayofweek >= 5
    w_vals = closed.loc[~is_weekend, "resolution_hours"].to_numpy(dtype=float)
    we_vals = closed.loc[is_weekend, "resolution_hours"].to_numpy(dtype=float)
    nw, nwe = len(w_vals), len(we_vals)
    mw, mwe = float(np.mean(w_vals)), float(np.mean(we_vals))
    sw2, swe2 = float(np.var(w_vals, ddof=1)), float(np.var(we_vals, ddof=1))
    se_w = float(np.sqrt(sw2 / nw + swe2 / nwe))
    t2 = float((mw - mwe) / se_w)
    df2 = nw + nwe - 2
    p2 = float(2.0 * stats.t.sf(abs(t2), df=df2))
    rows.append(
        {
            "test_id": "T2",
            "description": "Two-sample comparison of weekday vs weekend resolution hours",
            "statistic": t2,
            "df": df2,
            "p_value": p2,
            "decision": "reject_H0" if p2 < alpha else "fail_to_reject_H0",
        }
    )

    # T3: paired t-test on agents hours_before - hours_after
    agents = pd.read_csv(agents_path)
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    nd = len(diff)
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    df3 = nd - 1
    t3 = float(md / (sd / np.sqrt(nd)))
    p3 = float(2.0 * stats.t.sf(abs(t3), df=df3))
    rows.append(
        {
            "test_id": "T3",
            "description": "Paired t-test of agent hours_before minus hours_after",
            "statistic": t3,
            "df": df3,
            "p_value": p3,
            "decision": "reject_H0" if p3 < alpha else "fail_to_reject_H0",
        }
    )

    # T4: one-way ANOVA across four metro cities (df reported as between-groups = 3)
    metro_df = closed[closed["city"].isin(METRO_CITIES)]
    groups = [
        metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float)
        for c in METRO_CITIES
    ]
    f4, p4 = stats.f_oneway(*groups)
    f4 = float(f4)
    p4 = float(p4)
    df4_between = len(METRO_CITIES) - 1
    rows.append(
        {
            "test_id": "T4",
            "description": "One-way ANOVA of resolution hours across four metro cities",
            "statistic": f4,
            "df": df4_between,
            "p_value": p4,
            "decision": "reject_H0" if p4 < alpha else "fail_to_reject_H0",
        }
    )

    # T5: chi-square test of independence between four metro cities and channel
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2, p5, dof5, _ = stats.chi2_contingency(ct)
    chi2 = float(chi2)
    p5 = float(p5)
    rows.append(
        {
            "test_id": "T5",
            "description": "Chi-square test of independence between metro city and channel",
            "statistic": chi2,
            "df": int(dof5),
            "p_value": p5,
            "decision": "reject_H0" if p5 < alpha else "fail_to_reject_H0",
        }
    )

    pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]).to_csv(
        os.path.join(out_dir, "hypothesis_tests.csv"), index=False
    )


def task4_intervals_and_error_rates(closed: pd.DataFrame, out_dir: str = "outputs") -> None:
    ci_rows = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        se = sd / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        margin = t_crit * se
        ci_rows.append(
            {
                "city": city,
                "n": int(n),
                "mean": mean,
                "ci_low": float(mean - margin),
                "ci_high": float(mean + margin),
            }
        )
    pd.DataFrame(ci_rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv(
        os.path.join(out_dir, "confidence_intervals.csv"), index=False
    )

    base_vals = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(np.mean(base_vals))
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    err_rows = []

    for true_mean, sample_size in scenarios:
        shifted = base_vals + (true_mean - base_mean)
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(2000):
            draw = rng.choice(shifted, size=sample_size, replace=True)
            s_mean = float(np.mean(draw))
            s_sd = float(np.std(draw, ddof=1))
            if s_sd == 0.0:
                continue
            t_stat = abs((s_mean - 24.0) / (s_sd / np.sqrt(sample_size)))
            if t_stat > t_crit:
                rejections += 1
        err_rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": float(rejections / 2000.0),
            }
        )

    pd.DataFrame(err_rows, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        os.path.join(out_dir, "error_rates.csv"), index=False
    )


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets("data/clean/tickets.csv")
    task1_descriptives_and_outliers(closed, "outputs")
    task2_sampling_and_clt(closed, "outputs")
    task3_hypothesis_tests(closed, "data/agents.csv", "outputs")
    task4_intervals_and_error_rates(closed, "outputs")


if __name__ == "__main__":
    main()