import json
import os
import time
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]
CANDIDATE_COLS = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES


def load_features(path: str = "outputs/subscriber_features.csv") -> pd.DataFrame:
    # Read in file order (by subscriber_id) without sorting or shuffling
    return pd.read_csv(path)


def prepare_clean_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    work = df[CANDIDATE_COLS].copy()
    work["tickets_90d"] = work["tickets_90d"].fillna(0)
    work["high_priority_tickets"] = work["high_priority_tickets"].fillna(0)
    X = pd.get_dummies(work, columns=CATEGORICAL_CANDIDATES, drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return X, y


def build_lr_pipeline(class_weight=None):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED, class_weight=class_weight),
    )


def task1_split_and_baseline(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, out_dir: str = "outputs") -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    lazy_pred = np.zeros(len(y_test), dtype=int)
    payload = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(accuracy_score(y_test, lazy_pred)),
        "lazy_recall": float(recall_score(y_test, lazy_pred, zero_division=0)),
    }
    with open(os.path.join(out_dir, "split_and_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def task2_leakage(df: pd.DataFrame, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series, out_dir: str = "outputs") -> None:
    y_all = df["churned"].astype(int).to_numpy()
    scan_features = list(NUMERIC_CANDIDATES) + ["retention_offer_declined", "cancellation_reason"]
    scan_rows = []

    for feat in scan_features:
        if feat == "cancellation_reason":
            s = df[feat].fillna("").astype(str).str.strip().ne("").astype(float)
        else:
            s = df[feat].astype(float)
        if s.isna().any():
            s = s.fillna(float(s.median()))
        vals = s.to_numpy(dtype=float)
        if np.unique(vals).size < 2:
            auc_dir_free = 0.5
        else:
            raw_auc = float(roc_auc_score(y_all, vals))
            auc_dir_free = max(raw_auc, 1.0 - raw_auc)
        scan_rows.append(
            {
                "feature": feat,
                "single_feature_auc": auc_dir_free,
                "flagged": bool(auc_dir_free >= 0.90),
            }
        )

    pd.DataFrame(scan_rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        os.path.join(out_dir, "leakage_scan.csv"), index=False
    )

    # Clean model
    clean_pipe = build_lr_pipeline()
    clean_pipe.fit(X_train, y_train)
    clean_probs = clean_pipe.predict_proba(X_test)[:, 1]
    clean_auc = float(roc_auc_score(y_test, clean_probs))
    clean_coefs = np.abs(clean_pipe.named_steps["logisticregression"].coef_[0])

    # With leaks model
    leak_extra_train = pd.DataFrame(index=X_train.index)
    leak_extra_test = pd.DataFrame(index=X_test.index)
    for col in ["retention_offer_declined", "cancellation_reason"]:
        if col == "cancellation_reason":
            ser = df[col].fillna("").astype(str).str.strip().ne("").astype(float)
        else:
            ser = df[col].astype(float)
        med_val = float(ser.loc[X_train.index].median())
        leak_extra_train[col] = ser.loc[X_train.index].fillna(med_val)
        leak_extra_test[col] = ser.loc[X_test.index].fillna(med_val)

    X_train_leaks = pd.concat([X_train, leak_extra_train], axis=1)
    X_test_leaks = pd.concat([X_test, leak_extra_test], axis=1)
    leak_pipe = build_lr_pipeline()
    leak_pipe.fit(X_train_leaks, y_train)
    leak_probs = leak_pipe.predict_proba(X_test_leaks)[:, 1]
    leak_auc = float(roc_auc_score(y_test, leak_probs))
    leak_coefs = np.abs(leak_pipe.named_steps["logisticregression"].coef_[0])

    def summarize_coefs(abs_c: np.ndarray) -> tuple[float, float]:
        idx_max = int(np.argmax(abs_c))
        largest = float(abs_c[idx_max])
        others = np.delete(abs_c, idx_max)
        median_other = float(np.median(others)) if len(others) > 0 else 0.0
        return largest, median_other

    c_max, c_med = summarize_coefs(clean_coefs)
    l_max, l_med = summarize_coefs(leak_coefs)

    comp_rows = [
        {
            "variant": "clean",
            "test_auc": clean_auc,
            "largest_abs_coefficient": c_max,
            "median_abs_other_coefficients": c_med,
        },
        {
            "variant": "with_leaks",
            "test_auc": leak_auc,
            "largest_abs_coefficient": l_max,
            "median_abs_other_coefficients": l_med,
        },
    ]
    pd.DataFrame(
        comp_rows,
        columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"],
    ).to_csv(os.path.join(out_dir, "leakage_model_comparison.csv"), index=False)


def get_models_dict() -> dict[str, object]:
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3, p=2),
        "knn_k5": KNeighborsClassifier(n_neighbors=5, p=2),
        "knn_k7": KNeighborsClassifier(n_neighbors=7, p=2),
        "knn_k9": KNeighborsClassifier(n_neighbors=9, p=2),
        "knn_k11": KNeighborsClassifier(n_neighbors=11, p=2),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }


def task3_model_comparison(X_train: pd.DataFrame, y_train: pd.Series, out_dir: str = "outputs") -> None:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    for name, est in get_models_dict().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        t0 = time.perf_counter()
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        elapsed = (time.perf_counter() - t0) / 5.0

        f1_scores = res["test_f1"]
        auc_scores = res["test_roc_auc"]
        acc_scores = res["test_accuracy"]
        tr_acc_scores = res["train_accuracy"]

        auc_mean = float(np.mean(auc_scores))
        auc_std = float(np.std(auc_scores, ddof=1))

        rows.append(
            {
                "model": name,
                "cv_f1_mean": float(np.mean(f1_scores)),
                "cv_f1_std": float(np.std(f1_scores, ddof=1)),
                "cv_auc_mean": auc_mean,
                "cv_auc_std": auc_std,
                "cv_auc_low": float(auc_mean - 2.0 * auc_std),
                "cv_auc_high": float(auc_mean + 2.0 * auc_std),
                "cv_accuracy_mean": float(np.mean(acc_scores)),
                "train_accuracy_mean": float(np.mean(tr_acc_scores)),
                "fit_seconds_mean": float(elapsed),
            }
        )

    cols = [
        "model",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_auc_mean",
        "cv_auc_std",
        "cv_auc_low",
        "cv_auc_high",
        "cv_accuracy_mean",
        "train_accuracy_mean",
        "fit_seconds_mean",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(out_dir, "model_comparison.csv"), index=False)


def task4_imbalance(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    baseline_payload: dict,
    out_dir: str = "outputs",
) -> None:
    def eval_strategy(strat_name: str, probs: np.ndarray) -> dict:
        preds = (probs >= 0.5).astype(int)
        return {
            "strategy": strat_name,
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
        }

    # (a) none
    pipe_none = build_lr_pipeline(class_weight=None)
    pipe_none.fit(X_train, y_train)
    probs_none = pipe_none.predict_proba(X_test)[:, 1]

    # (b) class_weight="balanced"
    pipe_bal = build_lr_pipeline(class_weight="balanced")
    pipe_bal.fit(X_train, y_train)
    probs_bal = pipe_bal.predict_proba(X_test)[:, 1]

    # (c) SMOTE on scaled training rows only
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_tr_scaled = scl.fit_transform(imp.fit_transform(X_train))
    X_te_scaled = scl.transform(imp.transform(X_test))

    sm = SMOTE(random_state=SEED)
    X_tr_smote, y_tr_smote = sm.fit_resample(X_tr_scaled, y_train)
    lr_smote = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_smote.fit(X_tr_smote, y_tr_smote)
    probs_smote = lr_smote.predict_proba(X_te_scaled)[:, 1]

    imb_rows = [
        eval_strategy("none", probs_none),
        eval_strategy("class_weight_balanced", probs_bal),
        eval_strategy("smote", probs_smote),
    ]
    pd.DataFrame(
        imb_rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]
    ).to_csv(os.path.join(out_dir, "imbalance_comparison.csv"), index=False)

    baseline_payload["smote_train_rows"] = int(len(y_tr_smote))
    baseline_payload["smote_train_churners"] = int(np.sum(y_tr_smote))
    with open(os.path.join(out_dir, "split_and_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(baseline_payload, f, indent=2)


def task5_threshold(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series, out_dir: str = "outputs") -> float:
    pipe = build_lr_pipeline(class_weight=None)
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy(dtype=int)

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    rows = []

    for th in thresholds:
        pred = (probs >= th).astype(int)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = float(tp * 0.35 * 4800.0 - (tp + fp) * 500.0)

        rows.append(
            {
                "threshold": th,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "net_value_inr": net_val,
            }
        )

    df_th = pd.DataFrame(
        rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"]
    )
    df_th.to_csv(os.path.join(out_dir, "threshold_table.csv"), index=False)

    best_nv_idx = int(df_th["net_value_inr"].idxmax())
    best_th = float(df_th.loc[best_nv_idx, "threshold"])
    best_nv = float(df_th.loc[best_nv_idx, "net_value_inr"])

    max_f1 = float(df_th["f1"].max())
    f1_ties = df_th[np.isclose(df_th["f1"], max_f1, atol=1e-12, rtol=0.0)].sort_values("threshold")
    f1_opt_th = float(f1_ties.iloc[0]["threshold"])
    f1_opt_nv = float(f1_ties.iloc[0]["net_value_inr"])

    chosen_payload = {
        "threshold": best_th,
        "net_value_inr": best_nv,
        "f1_optimal_threshold": f1_opt_th,
        "net_value_at_f1_optimal_inr": f1_opt_nv,
    }
    with open(os.path.join(out_dir, "chosen_threshold.json"), "w", encoding="utf-8") as f:
        json.dump(chosen_payload, f, indent=2)

    return best_th


def task6_coefficients_and_oof(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, X_train: pd.DataFrame, y_train: pd.Series, chosen_th: float, out_dir: str = "outputs") -> None:
    pipe = build_lr_pipeline(class_weight=None)
    pipe.fit(X_train, y_train)
    coefs = pipe.named_steps["logisticregression"].coef_[0]

    coef_rows = [
        {"feature": feat, "coefficient": float(val)}
        for feat, val in zip(X.columns, coefs)
    ]
    pd.DataFrame(coef_rows, columns=["feature", "coefficient"]).to_csv(
        os.path.join(out_dir, "lr_coefficients.csv"), index=False
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_rounded = np.round(oof_probs, 4)

    def assign_band(p: float, t: float) -> str:
        if p >= t:
            return "High"
        if p >= t / 2.0:
            return "Medium"
        return "Low"

    bands = [assign_band(float(p), chosen_th) for p in oof_rounded]
    scores_df = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": oof_rounded,
            "risk_band": bands,
        }
    )
    scores_df.to_csv(os.path.join(out_dir, "churn_scores.csv"), index=False)

    oof_auc = float(roc_auc_score(y, oof_probs))
    rows_per_band = {}
    churn_rate_per_band = {}
    for b in ["High", "Medium", "Low"]:
        mask = scores_df["risk_band"] == b
        rows_per_band[b] = int(mask.sum())
        churn_rate_per_band[b] = float(y[mask].mean()) if int(mask.sum()) > 0 else 0.0

    summary_payload = {
        "oof_roc_auc": oof_auc,
        "threshold": float(chosen_th),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open(os.path.join(out_dir, "churn_scores_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    df = load_features("outputs/subscriber_features.csv")
    X, y = prepare_clean_xy(df)

    baseline_payload = task1_split_and_baseline(df, X, y, "outputs")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    task2_leakage(df, X_train, X_test, y_train, y_test, "outputs")
    task3_model_comparison(X_train, y_train, "outputs")
    task4_imbalance(X_train, X_test, y_train, y_test, baseline_payload, "outputs")
    chosen_th = task5_threshold(X_train, X_test, y_train, y_test, "outputs")
    task6_coefficients_and_oof(df, X, y, X_train, y_train, chosen_th, "outputs")


if __name__ == "__main__":
    main()