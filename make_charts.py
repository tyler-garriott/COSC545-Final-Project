"""Slide charts from the LLM labels (data/labels/). Writes PNGs to figures/.

  python make_charts.py        (needs matplotlib)

1. ai_changes_by_year.png  - AI-related clause changes per year, split into new
   restrictions, loosened rules, and changes that alter no rule.
2. who_benefits.png        - for rule changes, how many favor the company vs users.
3. ai_topics_by_year.png   - AI-related changes per year for each AI topic, as small
   multiples on one shared axis (seven topics are too many hues for one chart).
4. pipeline_funnel.png     - the count each pipeline stage produced. Stages count
   different units, so they are boxes in a row, not bars on one axis.
5. policy_length.png       - word count of the same 730 website policies each July 1
   (median and middle half), from data/clean/text_versions.csv.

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


CLEAN = HERE / "data" / "clean"


def chart_funnel(labels):
    from matplotlib.patches import FancyBboxPatch

    text_rep = json.loads((CLEAN / "text_report.json").read_text())
    diff_rep = json.loads((CLEAN / "diff_report.json").read_text())
    with open(LABELS / "items.jsonl", encoding="utf-8") as f:
        n_flagged = sum(1 for _ in f)
    tv, pv = text_rep["tranco_versions"], text_rep["provider_versions"]
    stages = [
        (text_rep["tranco_captures"]["captures"] + text_rep["provider_captures"]["captures"],
         "archived\ncaptures", "Wayback CDX API;\nmonthly, 2022-2026;\n1,500 sites + 5 providers"),
        (sum(text_rep["fetch_status"].values()),
         "pages\nfetched", "Text extracted;\nsplit over 4 machines\nfor rate limits"),
        (tv["text_versions"] + pv["text_versions"],
         "distinct\nversions", f"Deduplicated on text,\nnot archive fingerprint\n({tv['digest_versions'] + pv['digest_versions']:,} before)"),
        (diff_rep["tranco"]["clause_changes"] + diff_rep["provider"]["clause_changes"],
         "clause\nchanges", "Consecutive versions\nsplit into clauses\nand compared"),
        (n_flagged, "flagged as\npossibly AI", "Keyword filter (English\n+ 13 languages); rewrites,\ndate edits left out"),
        (len(labels), "AI-related", "Claude Opus 5.5 labeled\ntype, topic and who\nbenefits (~$11)"),
        (sum(r["change_type"] in ("new_restriction", "loosened_rule") for r in labels),
         "change an\nAI rule", "New restrictions\nor loosened rules"),
    ]
    fig = plt.figure(figsize=(13.33, 7.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.33)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    n, left, right, gap = len(stages), 0.55, 12.78, 0.32
    w = (right - left - gap * (n - 1)) / n
    top, h = 5.45, 2.3
    for i, (num, unit, how) in enumerate(stages):
        x = left + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor="#f4f4f4", edgecolor="#e2e2e2", linewidth=1))
        ax.text(x + w / 2, top - 0.62, f"{num:,}", ha="center", va="center", fontsize=23,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, top - 1.45, unit, ha="center", va="center", fontsize=13.5, color=INK,
                linespacing=1.15)
        ax.text(x + w / 2, top - h - 0.25, how, ha="center", va="top", fontsize=10.5, color=INK2,
                linespacing=1.35)
        if i < n - 1:
            ax.annotate("", xy=(x + w + gap - 0.05, top - h / 2), xytext=(x + w + 0.05, top - h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=1.6, mutation_scale=14))
    first, last = stages[0][0], stages[-1][0]
    ax.text(0.55, 7.05, f"From {first:,} archived snapshots to {last:,} AI rule changes",
            fontsize=21, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(0.55, 6.6, "What each stage of the pipeline produced", fontsize=14, color=INK2,
            ha="left", va="center")
    ax.text(0.55, 0.28, SOURCE, fontsize=9.5, color=INK2, ha="left", va="center")
    path = OUT / "pipeline_funnel.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def length_panel():
    """Word count of each website policy in effect on July 1 of every year, for the
    policies that have a version in effect in all years (same documents throughout)."""
    by_doc = {}
    with open(CLEAN / "text_versions.csv", newline="", encoding="utf-8") as f:
        for v in csv.DictReader(f):
            if v["layer"] == "tranco":
                by_doc.setdefault(v["doc_id"], []).append(v)
    years = ["2022", "2023", "2024", "2025", "2026"]
    panel = []
    for vs in by_doc.values():
        vs.sort(key=lambda v: v["first_seen"])
        row = []
        for y in years:
            cur = [v for v in vs if v["first_seen"] <= f"{y}0701000000"]
            row.append(int(cur[-1]["n_words"]) if cur else None)
        if all(r is not None for r in row):
            panel.append(row)
    return years, panel


def chart_length():
    import statistics

    years, panel = length_panel()
    med = [statistics.median(p[i] for p in panel) for i in range(len(years))]
    q1 = [statistics.quantiles([p[i] for p in panel], n=4)[0] for i in range(len(years))]
    q3 = [statistics.quantiles([p[i] for p in panel], n=4)[2] for i in range(len(years))]
    grew = sum(p[-1] > p[0] * 1.05 for p in panel)
    shrank = sum(p[-1] < p[0] * 0.95 for p in panel)

    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    xs = range(len(years))
    ax.fill_between(xs, q1, q3, color=GREEN, alpha=0.10, linewidth=0, zorder=2)
    ax.plot(xs, q3, color=GREEN, linewidth=1, alpha=0.45, zorder=3)
    ax.plot(xs, q1, color=GREEN, linewidth=1, alpha=0.45, zorder=3)
    ax.plot(xs, med, color=GREEN, linewidth=2.5, solid_capstyle="round", zorder=4)
    ax.scatter(xs, med, s=64, color=GREEN, edgecolor=SURFACE, linewidth=2, zorder=5)
    for i in (0, len(years) - 1):
        ax.text(i, med[i] + 260, f"{med[i]:,.0f}", ha="center", va="bottom", fontsize=14,
                fontweight="bold", color=INK)
        ax.text(i, q3[i] + 180, f"{q3[i]:,.0f}", ha="center", va="bottom", fontsize=12, color=INK2)
    ax.text(len(years) - 1 + 0.08, med[-1], " median", ha="left", va="center", fontsize=12.5, color=INK2)
    ax.text(len(years) - 1 + 0.08, q3[-1], " upper quartile", ha="left", va="center", fontsize=12.5,
            color=INK2)
    ax.text(len(years) - 1 + 0.08, q1[-1], " lower quartile", ha="left", va="center", fontsize=12.5,
            color=INK2)
    ax.set_xlim(-0.3, len(years) - 1 + 0.75)
    ax.set_ylim(0, max(q3) * 1.18)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"July {y}" for y in years], fontsize=13, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(0, int(max(q3) * 1.18) + 1, 2000))
    ax.set_yticklabels([f"{v:,}" for v in ax.get_yticks()])
    ax.set_ylabel("Words in the policy", fontsize=12)

    pct_med = med[-1] / med[0] - 1
    pct_q3 = q3[-1] / q3[0] - 1
    fig.text(0.06, 0.95, f"Policies got longer: {grew} of {len(panel)} grew, {shrank} shrank",
             fontsize=21, fontweight="bold", color=INK, ha="left")
    fig.text(0.06, 0.905,
             f"Same {len(panel)} website policies each July. Median +{pct_med:.0%}, upper quartile "
             f"+{pct_q3:.0%}; grew/shrank means by more than 5%.",
             fontsize=14, color=INK2, ha="left")
    fig.text(0.06, 0.025, "Source: Wayback Machine snapshots, 2022-2026; ToS and privacy policies of top "
             "1,500 Tranco sites with a version in effect every July. Word counts of extracted page text.",
             fontsize=9.5, color=INK2, ha="left")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.1)
    path = OUT / "policy_length.png"
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    items, labels = load()
    for p in (chart_by_year(items, labels), chart_who_benefits(labels), chart_topics(items, labels),
              chart_funnel(labels), chart_length()):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
