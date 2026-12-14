from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

ROOT = Path(__file__).resolve().parent.parent


def test_city_bar_properties():
    tickets = pd.read_csv(ROOT / "data/clean/tickets.csv")
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    plt.close(fig)


def test_resolution_hist_properties():
    tickets = pd.read_csv(ROOT / "data/clean/tickets.csv")
    fig = chart_resolution_hist(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert len(ax.patches) > 5
    plt.close(fig)


def test_corr_heatmap_properties():
    features = pd.read_csv(ROOT / "outputs/subscriber_features.csv")
    fig = chart_corr_heatmap(features)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)