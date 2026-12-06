"""Domain 1: quantitative charts (bar, grouped bar, line) rendered with matplotlib Agg."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from ..schema import AnswerType, DomainType, PerturbationType  # noqa: E402
from .base import BaseTaskGenerator, GroupSpec, derive_seed, format_number  # noqa: E402

SUB_TYPES = ("bar_chart", "grouped_bar", "line_chart")
QUESTION_KINDS = ("argmax", "argmin", "difference", "threshold_count")
PALETTE = ("#2563eb", "#f97316", "#16a34a")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

BAR_THEMES: tuple[dict[str, Any], ...] = (
    {"title": "Quarterly Revenue by Region", "metric": "revenue", "y_label": "Revenue (USD K)",
     "noun": "region", "plural": "regions",
     "categories": ["North", "South", "East", "West", "Central", "Pacific", "Atlantic", "Mountain", "Midwest"],
     "series": ["FY2024", "FY2025", "FY2026"], "range": (40, 420)},
    {"title": "Monthly Active Users by Product", "metric": "active users", "y_label": "Users (thousands)",
     "noun": "product", "plural": "products",
     "categories": ["Atlas", "Beacon", "Comet", "Delta", "Echo", "Falcon", "Granite", "Harbor", "Ion"],
     "series": ["iOS", "Android", "Web"], "range": (25, 300)},
    {"title": "Enzyme Activity by Sample", "metric": "enzyme activity", "y_label": "Activity (U/mL)",
     "noun": "sample", "plural": "samples",
     "categories": [f"Sample {c}" for c in "ABCDEFGHI"],
     "series": ["Control", "Treated", "Inhibited"], "range": (12, 260)},
    {"title": "Defects per Production Line", "metric": "defect count", "y_label": "Defects (count)",
     "noun": "production line", "plural": "production lines",
     "categories": [f"Line {i}" for i in range(1, 10)],
     "series": ["Shift A", "Shift B", "Shift C"], "range": (10, 180)},
    {"title": "Support Tickets Closed by Team", "metric": "tickets closed", "y_label": "Tickets closed",
     "noun": "team", "plural": "teams",
     "categories": ["Platform", "Payments", "Mobile", "Data", "Infra", "Security", "Growth", "Support", "Design"],
     "series": ["Q1", "Q2", "Q3"], "range": (30, 350)},
)

LINE_THEMES: tuple[dict[str, Any], ...] = (
    {"title": "Monthly Website Sessions", "metric": "sessions", "y_label": "Sessions (K)",
     "series": ["Organic", "Paid", "Referral"], "range": (40, 400)},
    {"title": "Average Reactor Temperature", "metric": "temperature", "y_label": "Temperature (C)",
     "series": ["Reactor 1", "Reactor 2", "Reactor 3"], "range": (120, 480)},
    {"title": "Monthly Units Sold", "metric": "units sold", "y_label": "Units sold",
     "series": ["Store A", "Store B", "Store C"], "range": (50, 420)},
)

DIFFICULTY = {
    ("bar_chart", "argmax"): "easy", ("bar_chart", "argmin"): "easy",
    ("bar_chart", "difference"): "medium", ("bar_chart", "threshold_count"): "medium",
    ("grouped_bar", "argmax"): "medium", ("grouped_bar", "argmin"): "medium",
    ("grouped_bar", "difference"): "medium", ("grouped_bar", "threshold_count"): "hard",
    ("line_chart", "argmax"): "medium", ("line_chart", "argmin"): "medium",
    ("line_chart", "difference"): "hard", ("line_chart", "threshold_count"): "hard",
}


def _unique_values(rng: np.random.Generator, size: int, lo: int, hi: int, gap: int = 3) -> list[int]:
    """Uniform sample of `size` integers in [lo, hi) with pairwise gaps >= `gap` (no visual ties)."""
    span = hi - lo - (size - 1) * (gap - 1)
    base = np.sort(rng.choice(span, size=size, replace=False))
    vals = base + np.arange(size) * (gap - 1) + lo
    rng.shuffle(vals)
    return [int(v) for v in vals]


def _pick_threshold(rng: np.random.Generator, pool: list[int]) -> tuple[int, int]:
    """Return (threshold, count strictly above) with 1 <= count <= len(pool)-1 and threshold not in pool."""
    s = sorted(pool)
    idx = int(rng.integers(1, len(s)))
    candidates = list(range(s[idx - 1] + 1, s[idx]))
    fives = [c for c in candidates if c % 5 == 0]
    threshold = fives[int(rng.integers(len(fives)))] if fives else candidates[len(candidates) // 2]
    return threshold, len(s) - idx


def _figure_to_image(fig: Figure) -> Image.Image:
    canvas = fig.canvas
    canvas.draw()
    arr = np.asarray(canvas.buffer_rgba())
    return Image.fromarray(np.ascontiguousarray(arr[:, :, :3]))


class ChartTaskGenerator(BaseTaskGenerator):
    domain = DomainType.CHART
    supported_perturbations = (
        PerturbationType.CLEAN,
        PerturbationType.DECEPTIVE_AXIS,
        PerturbationType.VISUAL_CLUTTER,
        PerturbationType.LOW_CONTRAST_NOISE,
        PerturbationType.ROTATION_SKEW,
    )

    # ------------------------------------------------------------------ spec
    def build_spec(self, rng: np.random.Generator, seed: int) -> GroupSpec:
        sub_type = SUB_TYPES[int(rng.integers(len(SUB_TYPES)))]
        if sub_type == "line_chart":
            theme = LINE_THEMES[int(rng.integers(len(LINE_THEMES)))]
            n = int(rng.integers(6, 11))
            start = int(rng.integers(0, 13 - n))
            labels = list(MONTHS[start:start + n])
            k = int(rng.integers(1, 3))
            names = [theme["series"][i] for i in np.sort(rng.choice(len(theme["series"]), size=k, replace=False))]
            lo, hi = theme["range"]
            band = (hi - lo) // k
            # Disjoint value bands per series so point labels never collide.
            series = {
                name: _unique_values(rng, n, hi - (j + 1) * band, hi - j * band - 2)
                for j, name in enumerate(names)
            }
            noun, plural = "month", "months"
        else:
            theme = BAR_THEMES[int(rng.integers(len(BAR_THEMES)))]
            grouped = sub_type == "grouped_bar"
            n = int(rng.integers(4, 7)) if grouped else int(rng.integers(5, 9))
            idx = np.sort(rng.choice(len(theme["categories"]), size=n, replace=False))
            labels = [theme["categories"][i] for i in idx]
            k = int(rng.integers(2, 4)) if grouped else 1
            names = [theme["series"][i] for i in np.sort(rng.choice(len(theme["series"]), size=k, replace=False))]
            lo, hi = theme["range"]
            vals = _unique_values(rng, n * k, lo, hi)
            series = {name: vals[j * n:(j + 1) * n] for j, name in enumerate(names)}
            noun, plural = theme["noun"], theme["plural"]

        kind = QUESTION_KINDS[int(rng.integers(len(QUESTION_KINDS)))]
        metric = theme["metric"]
        target = names[int(rng.integers(len(names)))]
        params: dict[str, Any]

        if kind in ("argmax", "argmin"):
            vals = series[target]
            i = int(np.argmax(vals) if kind == "argmax" else np.argmin(vals))
            word = "highest" if kind == "argmax" else "lowest"
            gt, atype = labels[i], AnswerType.STRING
            params = {"series": target}
            if sub_type == "bar_chart":
                question = f"Which {noun} has the {word} {metric}?"
            elif sub_type == "grouped_bar":
                question = f"Which {noun} has the {word} {metric} for the '{target}' series?"
            else:
                question = f"In which month does '{target}' reach its {word} {metric}?"
        elif kind == "difference":
            atype = AnswerType.NUMBER
            if sub_type == "grouped_bar":
                li = int(rng.integers(len(labels)))
                a, b = (str(x) for x in rng.choice(names, size=2, replace=False))
                if series[a][li] < series[b][li]:
                    a, b = b, a
                params = {"series_a": a, "label_a": labels[li], "series_b": b, "label_b": labels[li]}
                question = f"For {labels[li]}, what is the '{a}' value minus the '{b}' value?"
            else:
                i, j = (int(x) for x in rng.choice(len(labels), size=2, replace=False))
                if series[target][i] < series[target][j]:
                    i, j = j, i
                params = {"series_a": target, "label_a": labels[i], "series_b": target, "label_b": labels[j]}
                if sub_type == "bar_chart":
                    question = f"What is the {metric} of {labels[i]} minus the {metric} of {labels[j]}?"
                else:
                    question = f"For '{target}', what is the value in {labels[i]} minus the value in {labels[j]}?"
            va = series[params["series_a"]][labels.index(params["label_a"])]
            vb = series[params["series_b"]][labels.index(params["label_b"])]
            gt = format_number(va - vb)
        else:
            atype = AnswerType.NUMBER
            used = list(names) if sub_type == "grouped_bar" else [target]
            pool = [v for s in used for v in series[s]]
            threshold, count = _pick_threshold(rng, pool)
            params = {"series": used, "threshold": threshold}
            gt = str(count)
            if sub_type == "bar_chart":
                question = f"How many {plural} have a {metric} strictly above {threshold}?"
            elif sub_type == "grouped_bar":
                question = f"Counting every bar in the chart, how many bars have a value strictly above {threshold}?"
            else:
                question = f"How many {plural} have a '{target}' value strictly above {threshold}?"

        title = theme["title"] if sub_type != "bar_chart" else f"{theme['title']} ({names[0]})"
        metadata = {
            "chart_type": sub_type,
            "title": title,
            "y_label": theme["y_label"],
            "x_label": "Month" if sub_type == "line_chart" else noun.title(),
            "x_labels": labels,
            "series": series,
            "question_kind": kind,
            "params": params,
        }
        return GroupSpec(
            sub_type=sub_type,
            difficulty=DIFFICULTY[(sub_type, kind)],
            question=question,
            ground_truth=gt,
            answer_type=atype,
            metadata=metadata,
            tolerance=0.01,
        )

    # ---------------------------------------------------------------- render
    def render(self, spec: GroupSpec, perturbation: PerturbationType, seed: int) -> Image.Image:
        md = spec.metadata
        rng = np.random.default_rng(derive_seed(seed, "chart-render", perturbation.value))
        clutter = perturbation == PerturbationType.VISUAL_CLUTTER
        deceptive = perturbation == PerturbationType.DECEPTIVE_AXIS

        fig = Figure(figsize=(8, 5), dpi=100, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.1, right=0.74 if clutter else 0.97, bottom=0.2 if clutter else 0.12, top=0.84)

        labels: list[str] = md["x_labels"]
        series: dict[str, list[int]] = md["series"]
        names = list(series)
        x = np.arange(len(labels))
        all_vals = [v for vs in series.values() for v in vs]
        vmin, vmax = min(all_vals), max(all_vals)
        label_fs = 9 if len(names) == 1 else 8

        if md["chart_type"] == "line_chart":
            means = {n: float(np.mean(series[n])) for n in names}
            top_name = max(means, key=means.get)
            for j, name in enumerate(names):
                vals = series[name]
                ax.plot(x, vals, marker="o", lw=2.2, ms=6, color=PALETTE[j], label=name, zorder=3)
                above = name == top_name
                for xi, v in zip(x, vals):
                    ax.annotate(str(v), (xi, v), textcoords="offset points", xytext=(0, 7 if above else -7),
                                ha="center", va="bottom" if above else "top", fontsize=label_fs,
                                color=PALETTE[j], fontweight="bold", zorder=4,
                                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
        else:
            k = len(names)
            width = 0.6 if k == 1 else 0.8 / k
            for j, name in enumerate(names):
                offs = (j - (k - 1) / 2) * width
                bars = ax.bar(x + offs, series[name], width=width * 0.92, color=PALETTE[j],
                              label=name, edgecolor="white", zorder=3)
                ax.bar_label(bars, labels=[str(v) for v in series[name]], padding=2,
                             fontsize=label_fs, zorder=4)

        if deceptive:
            span = vmax - vmin
            ax.set_ylim(vmin - 0.08 * span, vmax + 0.12 * span)
        else:
            ax.set_ylim(0, vmax * 1.15)
        ax.set_xlim(-0.6, len(labels) - 0.4)

        ax.set_xticks(x)
        if clutter:
            ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=10)
        else:
            ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(md["y_label"], fontsize=10)
        ax.set_xlabel(md["x_label"], fontsize=10)
        fig.suptitle(md["title"], x=0.1, y=0.965, ha="left", fontsize=13, fontweight="bold")
        if len(names) > 1 or md["chart_type"] != "bar_chart":
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=len(names), frameon=False, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        if clutter:
            ax.set_facecolor("#f7f7f2")
            ax.minorticks_on()
            ax.grid(True, which="major", color="#9ca3af", lw=0.9, zorder=0)
            ax.grid(True, which="minor", color="#c4c8ce", lw=0.6, ls=":", zorder=0)
            ax.set_axisbelow(True)
            decoy = int(rng.integers(vmin, vmax + 1))
            ax.axhline(decoy, ls="--", color="#dc2626", lw=1.2, zorder=2)
            fig.text(0.5, 0.5, "DRAFT - INTERNAL", fontsize=54, color="gray", alpha=0.17, rotation=28,
                     ha="center", va="center", zorder=10)
            fig.text(0.765, 0.62,
                     f"NOTE\nPrelim. figures\nTarget line: {decoy}\nSource: unaudited\nexport v{int(rng.integers(2, 9))}",
                     fontsize=9, va="top", ha="left",
                     bbox=dict(boxstyle="round,pad=0.5", fc="#fff3c4", ec="#d97706", lw=1.2))
        else:
            ax.yaxis.grid(True, color="#d0d0d0", lw=0.8, zorder=0)
            ax.set_axisbelow(True)

        return _figure_to_image(fig)
