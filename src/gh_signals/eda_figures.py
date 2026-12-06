"""Draws the annotated exploratory data analysis figures used in the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from gh_signals.build_dataset import DATA_DIR

FIGURES_DIR = Path(__file__).parents[2] / "docs" / "figures"
GOOD_COLOR = "#002D45"
UNCERTAIN_COLOR = "#D9822B"
DAYS_PER_YEAR = 365.25


def plot_age(data: pd.DataFrame) -> None:
    """Saves overlaid age histograms for the two classes."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = [float(edge) for edge in range(20)]
    ages = {label: data.loc[data["label"] == label, "age_days"] / DAYS_PER_YEAR for label in ("good", "uncertain")}
    ax.hist(ages["good"], bins=bins, color=GOOD_COLOR, alpha=0.85, label="Known good (82)")
    ax.hist(ages["uncertain"], bins=bins, color=UNCERTAIN_COLOR, alpha=0.85, label="Uncertain (24)")
    for label, color in (("good", GOOD_COLOR), ("uncertain", UNCERTAIN_COLOR)):
        ax.axvline(ages[label].median(), color=color, linestyle="--", linewidth=1.5)
    ax.annotate(
        f"Uncertain median: {ages['uncertain'].median():.1f} yr",
        xy=(ages["uncertain"].median() + 0.05, 12),
        xytext=(2.4, 12.5),
        arrowprops={"arrowstyle": "->"},
    )
    ax.annotate(
        f"Good median: {ages['good'].median():.1f} yr",
        xy=(ages["good"].median() + 0.05, 10.2),
        xytext=(12.3, 12.5),
        arrowprops={"arrowstyle": "->"},
    )
    young = data[data["age_days"] < DAYS_PER_YEAR]
    ax.set_ylim(0, 18)
    ax.text(
        1.4,
        15.6,
        f"{(young['label'] == 'uncertain').sum()} of {len(young)} repos under 1 year old are uncertain",
        ha="left",
        fontsize=10,
    )
    ax.set_xlabel("Repository age (years)")
    ax.set_ylabel("Number of repositories")
    ax.set_title("Known-good repositories are far older than uncertain ones")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "age_distribution.png", dpi=200)
    plt.close(fig)


def plot_engagement(data: pd.DataFrame) -> None:
    """Saves box plots of three engagement and reputation signals on a log scale."""
    panels = [
        ("subscriber_star_ratio", "Watchers per 1,000 stars", 1000),
        ("fork_star_ratio", "Forks per 100 stars", 100),
        ("owner_followers", "Owner followers", 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))
    for ax, (column, title, scale) in zip(axes, panels, strict=True):
        groups = [data.loc[data["label"] == label, column] * scale for label in ("good", "uncertain")]
        positive = [group[group > 0] for group in groups]
        box = ax.boxplot(positive, tick_labels=["Good", "Uncertain"], patch_artist=True, widths=0.5)
        for patch, color in zip(box["boxes"], (GOOD_COLOR, UNCERTAIN_COLOR), strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        for median in box["medians"]:
            median.set_color("white")
        ax.set_yscale("log")
        ax.set_title(title)
        for position, group in enumerate(positive, start=1):
            ax.annotate(
                f"median {group.median():,.1f}" if group.median() < 100 else f"median {int(group.median() + 0.5):,}",
                xy=(position, group.median()),
                xytext=(position + 0.28, group.median() * 1.8),
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": "grey"},
            )
    fig.suptitle("Good repositories have more real engagement for their stars and better-known owners")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "engagement_signals.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_DIR / "features.csv")
    plot_age(data)
    plot_engagement(data)


if __name__ == "__main__":
    main()
