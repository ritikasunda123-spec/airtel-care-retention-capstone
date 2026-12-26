"""Chart-drawing functions checked by assertions on their properties."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    df = tickets.copy()
    hours = df["resolution_hours"].astype(str).str.strip()
    df = df[hours != ""].copy()
    df["resolution_hours"] = pd.to_numeric(hours[hours != ""], errors="coerce")
    return df


def chart_city_bar(tickets):
    df = _closed(tickets)
    means = df[df["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    overall = df["resolution_hours"].mean()
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values, color="steelblue")
    ax.set_ylim(0, means.max() * 1.2)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title("Metro mean resolution hours (overall %.2f h)" % overall)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    df = _closed(tickets)
    values = df["resolution_hours"]
    fig, ax = plt.subplots()
    ax.hist(values, bins=20, color="seagreen", edgecolor="white")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Resolution hours distribution (n=%d, mean %.2f h)" % (len(values), values.mean()))
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    num = features.select_dtypes(include="number")
    corr = num.corr()
    off = corr.where(~np.eye(len(corr), dtype=bool))
    peak = float(off.abs().max().max())
    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=False, cmap="coolwarm", ax=ax)
    ax.set_title("Feature correlations (%d numeric columns, peak |r| %.2f)" % (len(corr), peak))
    fig.tight_layout()
    return fig
