"""Slide charts from the LLM labels (data/labels/). Writes PNGs to figures/.

  python make_charts.py        (needs matplotlib)

1. ai_changes_by_year.png  - AI-related clause changes per year, split into new
   restrictions, loosened rules, and changes that alter no rule.
2. who_benefits.png        - for rule changes, how many favor the company vs users.
3. ai_topics_by_year.png   - AI-related changes per year for each AI topic, as small
   multiples on one shared axis (seven topics are too many hues for one chart).

Colors come from the dataviz reference palette and were validated for CVD
separation (blue/orange, aqua/violet; each pair is used in one chart only).
Values are labeled directly on the marks (two of the hues are under 3:1
contrast on white, so color never carries a value alone).
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
LABELS = HERE / "data" / "labels"
OUT = HERE / "figures"

# Palette (light surface) and chart chrome.
BLUE, ORANGE = "#257de0", "#f47230"      # categorical slots 1-2
AQUA, VIOLET = "#00b894", "#6a4ce2"      # categorical slots 3, 7
GREEN = "#008a17"                        # slot 6: single-hue topic panels (4.5:1 on white)
DEEMPH = "#d4d4d4"                       # context: changes that alter no rule
INK, INK2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
SOURCE = ("Source: Wayback Machine snapshots, 2022-2026; top 1,500 Tranco sites (ToS + privacy) "
          "and 5 AI providers' usage policies. Labels by Claude Opus 5.5; human validation in progress.")

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
})


def load():
    items = {}
    with open(LABELS / "items.jsonl", encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["change_id"]] = it
    with open(LABELS / "llm_labels.csv", newline="", encoding="utf-8") as f:
        labels = [r for r in csv.DictReader(f) if r["status"] == "ok" and r["ai_related"] == "1"]
    return items, labels


def text_on(color):
    """White label on the saturated fills, near-black on the light gray."""
    return INK if color == DEEMPH else "#ffffff"


def chart_by_year(items, labels):
    years = sorted({items[r["change_id"]]["observed_by"][:4] for r in labels})
    groups = [("New restrictions", BLUE, {"new_restriction"}),
              ("Loosened rules", ORANGE, {"loosened_rule"}),
              ("No rule change (clarification or rewording)", DEEMPH,
               {"clarification", "wording_change"})]
    counts = Counter((items[r["change_id"]]["observed_by"][:4], r["change_type"]) for r in labels)
    data = {name: [sum(counts[(y, t)] for t in types) for y in years] for name, _, types in groups}
    totals = [sum(data[n][i] for n, _, _ in groups) for i in range(len(years))]

    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    width = 0.42
    bottoms = [0] * len(years)
    for name, color, _ in groups:
        vals = data[name]
        # 2px surface-colored gap between stacked segments.
        ax.bar(years, vals, width, bottom=bottoms, color=color, edgecolor=SURFACE,
               linewidth=2, label=name, zorder=3)
        for i, v in enumerate(vals):
            if v >= 40:  # print inside only where the number fits with room to spare
                ax.text(i, bottoms[i] + v / 2, f"{v:,}", ha="center", va="center",
                        fontsize=12, color=text_on(color), zorder=4)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    for i, t in enumerate(totals):
        ax.text(i, t + 18, f"{t:,}", ha="center", va="bottom", fontsize=14,
                fontweight="bold", color=INK)

    ax.set_ylim(0, max(totals) * 1.12)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, labelsize=14, labelcolor=INK)
    ax.set_yticks(range(0, int(max(totals) * 1.12) + 1, 200))
    ax.set_yticklabels([f"{v:,}" for v in ax.get_yticks()])
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([y if y != "2026" else "2026\n(Jan-Nov)" for y in years])
    ax.set_ylabel("AI-related clause changes first observed", fontsize=12)

    restr, loos = sum(data["New restrictions"]), sum(data["Loosened rules"])
    n_docs = len({items[r["change_id"]]["doc_id"] for r in labels})
    fig.text(0.06, 0.95, "AI clauses changed more every year, and restrictions outpaced loosenings",
             fontsize=21, fontweight="bold", color=INK, ha="left")
    fig.text(0.06, 0.905,
             f"{sum(totals):,} AI-related changes across {n_docs:,} policies: {restr:,} new restrictions vs "
             f"{loos:,} loosened rules",
             fontsize=14, color=INK2, ha="left")
    ax.legend(loc="upper left", frameon=False, fontsize=12, ncol=3, bbox_to_anchor=(0, 1.04),
              handlelength=1.2, handleheight=1.0, columnspacing=1.6)
    fig.text(0.06, 0.025, SOURCE, fontsize=9.5, color=INK2, ha="left")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.13)
    path = OUT / "ai_changes_by_year.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def chart_who_benefits(labels):
    rows = [("New restrictions", "new_restriction"), ("Loosened rules", "loosened_rule")]
    c = Counter((r["change_type"], r["favors"]) for r in labels)
    fig, ax = plt.subplots(figsize=(13.33, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    height = 0.36
    for i, (name, t) in enumerate(rows):
        comp, users = c[(t, "company")], c[(t, "users")]
        y = len(rows) - 1 - i
        ax.barh(y, comp, height, color=VIOLET, edgecolor=SURFACE, linewidth=2, zorder=3,
                label="Favors the company" if i == 0 else None)
        ax.barh(y, users, height, left=comp, color=AQUA, edgecolor=SURFACE, linewidth=2, zorder=3,
                label="Favors users" if i == 0 else None)
        ax.text(comp / 2, y, f"{comp:,}", ha="center", va="center", color="#ffffff",
                fontsize=14, fontweight="bold", zorder=4)
        ax.text(comp + users / 2, y, f"{users:,}", ha="center", va="center", color="#ffffff",
                fontsize=14, fontweight="bold", zorder=4)
        share = comp / (comp + users)
        ax.text(comp + users + 12, y, f"{share:.0%} favor the company", ha="left", va="center",
                fontsize=13, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _ in reversed(rows)], fontsize=15, color=INK)
    ax.set_xlim(0, max(c[(t, "company")] + c[(t, "users")] for _, t in rows) * 1.32)
    ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("AI-related clause changes", fontsize=12)
    comp_all = sum(c[(t, "company")] for _, t in rows)
    users_all = sum(c[(t, "users")] for _, t in rows)
    fig.text(0.06, 0.92, "Most AI rule changes favor the company", fontsize=21,
             fontweight="bold", color=INK, ha="left")
    fig.text(0.06, 0.845,
             f"Of the AI clause changes that alter a rule, {comp_all:,} favor the company and "
             f"{users_all:,} favor users",
             fontsize=14, color=INK2, ha="left")
    ax.legend(loc="lower right", frameon=False, fontsize=12, ncol=2, bbox_to_anchor=(1, 1.0),
              handlelength=1.2, handleheight=1.0)
    fig.text(0.06, 0.03, SOURCE, fontsize=9.5, color=INK2, ha="left")
    fig.subplots_adjust(left=0.17, right=0.97, top=0.72, bottom=0.2)
    path = OUT / "who_benefits.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


TOPIC_NAMES = {
    "ai_features_and_disclosure": "AI features &\ndisclosure",
    "training_on_user_data": "Training on\nuser data",
    "ai_generated_content": "AI-generated\ncontent",
    "scraping_and_crawling": "Scraping &\ncrawling",
    "prohibited_ai_uses": "Prohibited\nAI uses",
    "automated_decisions": "Automated\ndecisions",
    "other_ai": "Other AI\ntopics",
}


def chart_topics(items, labels):
    years = sorted({items[r["change_id"]]["observed_by"][:4] for r in labels})
    counts = Counter((items[r["change_id"]]["observed_by"][:4], r["ai_topic"]) for r in labels)
    totals = Counter(r["ai_topic"] for r in labels)
    # Largest topic first; "other" always last.
    topics = sorted((t for t in TOPIC_NAMES if t != "other_ai"), key=lambda t: -totals[t]) + ["other_ai"]
    ymax = max(counts.values())

    fig, axes = plt.subplots(1, len(topics), figsize=(13.33, 7.5), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, t in zip(axes, topics):
        vals = [counts[(y, t)] for y in years]
        ax.bar(range(len(years)), vals, 0.62, color=GREEN, zorder=3)
        # Label selectively: the latest year and, if different, the peak.
        peak = max(range(len(vals)), key=lambda i: vals[i])
        for i in {len(vals) - 1, peak}:
            ax.text(i, vals[i] + ymax * 0.015, f"{vals[i]:,}", ha="center", va="bottom",
                    fontsize=11.5, fontweight="bold" if i == len(vals) - 1 else "normal", color=INK)
        ax.set_title(TOPIC_NAMES[t], fontsize=13.5, color=INK, loc="left", pad=10)
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels([f"'{y[2:]}" for y in years], fontsize=11)
        ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylim(0, ymax * 1.12)
    axes[0].set_ylabel("AI-related clause changes first observed", fontsize=12)
    axes[0].set_yticks(range(0, int(ymax * 1.12) + 1, 100))
    axes[0].set_yticklabels([f"{v:,}" for v in axes[0].get_yticks()])

    first = lambda t: counts[(years[0], t)]  # noqa: E731
    last = lambda t: counts[(years[-1], t)]  # noqa: E731
    fig.text(0.06, 0.95, "Disclosures of AI use drove the growth; scraping clauses held steady",
             fontsize=21, fontweight="bold", color=INK, ha="left")
    fig.text(0.06, 0.905,
             f"AI features & disclosure rose from {first('ai_features_and_disclosure')} changes in 2022 to "
             f"{last('ai_features_and_disclosure')} in 2026; AI-generated content from "
             f"{first('ai_generated_content')} to {last('ai_generated_content')}. '26 = Jan-Nov.",
             fontsize=14, color=INK2, ha="left")
    fig.text(0.06, 0.025, SOURCE, fontsize=9.5, color=INK2, ha="left")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.11, wspace=0.18)
    path = OUT / "ai_topics_by_year.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    items, labels = load()
    for p in (chart_by_year(items, labels), chart_who_benefits(labels), chart_topics(items, labels)):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
