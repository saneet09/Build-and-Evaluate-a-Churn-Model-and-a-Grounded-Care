import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets: pd.DataFrame) -> plt.Figure:
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    means = [
        float(closed.loc[closed["city"] == c, "resolution_hours"].mean())
        for c in METRO_CITIES
    ]
    overall_mean = float(np.mean(means))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(METRO_CITIES, means)
    ax.set_ylim(0, max(means) * 1.15 if means else 1.0)
    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(f"Mean Resolution Hours Across 4 Metro Cities (Avg: {overall_mean:.2f}h)")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets: pd.DataFrame) -> plt.Figure:
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].astype(float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=20)
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Distribution of Resolution Hours Across {len(vals)} Closed Tickets")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features: pd.DataFrame) -> plt.Figure:
    num_df = features.select_dtypes(include=[np.number])
    corr = num_df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.to_numpy(dtype=float), aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.index)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Feature Correlation Matrix ({len(corr.columns)} Numeric Features)")
    fig.tight_layout()
    return fig