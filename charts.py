import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def chart_city_bar(tickets: pd.DataFrame):
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    means = (
        closed[closed["city"].isin(metros)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(metros)
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(means.index, means.values, color=["#2b5c8f", "#3a7ca5", "#d95f02", "#4c956c"])
    ax.set_ylim(0, max(means.values) * 1.18)
    ax.set_ylabel("Mean Resolution Time (hours)")
    ax.set_xlabel("Metro City")
    ax.set_title(
        f"Hyderabad Averages {means['Hyderabad']:.1f}h Resolution vs Bengaluru's {means['Bengaluru']:.1f}h"
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.4, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets: pd.DataFrame):
    closed = tickets[tickets["resolution_hours"].notna()]["resolution_hours"].to_numpy(dtype=float)
    median_h = float(np.median(closed))
    mean_h = float(np.mean(closed))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(closed, bins=30, color="#2b5c8f", edgecolor="white", alpha=0.9)
    ax.axvline(median_h, color="#d95f02", linestyle="--", linewidth=1.5)
    ax.axvline(mean_h, color="#1b9e77", linestyle=":", linewidth=1.5)
    ax.set_xlabel("Resolution Time (hours)")
    ax.set_ylabel("Closed Ticket Count")
    ax.set_title(
        f"Resolution Time Is Right-Skewed (Mean {mean_h:.2f}h vs Median {median_h:.1f}h, n={len(closed)})"
    )
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features: pd.DataFrame):
    num_df = features.select_dtypes(include=[np.number]).copy()
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    cols = list(corr.columns)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="black")

    max_abs_r = float(np.max(np.abs(corr.values - np.eye(len(cols)))))
    ax.set_title(f"Subscriber Feature Correlations (Peak |r| = {max_abs_r:.2f} Across {len(cols)} Features)")
    fig.tight_layout()
    return fig