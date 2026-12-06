"""Automated validation gate: image integrity, answer well-formedness, independent re-derivation
of ground truth from metadata, and double-generation reproducibility."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Optional

import networkx as nx
import numpy as np
from PIL import Image

from .generators.base import BaseTaskGenerator, sha256_file
from .schema import AnswerType, DomainType, PerturbationType, TaskItem

MIN_WIDTH, MIN_HEIGHT, MIN_STD = 400, 300, 5.0
BOOLEAN_VALUES = {"Yes", "No"}


def resolve_image_path(task: TaskItem, base_dir: Optional[Path] = None) -> Path:
    p = Path(task.image_path)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return p


# --------------------------------------------------------------------------- image + answer checks
def _check_image(task: TaskItem, path: Path, errors: list[str], notes: list[str]) -> None:
    if not path.exists():
        errors.append(f"image missing: {path}")
        return
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            mode, size = im.mode, im.size
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception as exc:  # noqa: BLE001 - any decode failure is a validation failure
        errors.append(f"image unreadable: {exc}")
        return
    if mode != "RGB":
        errors.append(f"image mode {mode} != RGB")
    if size[0] < MIN_WIDTH or size[1] < MIN_HEIGHT:
        errors.append(f"resolution {size[0]}x{size[1]} below {MIN_WIDTH}x{MIN_HEIGHT}")
    std = float(arr.std())
    if std <= MIN_STD:
        errors.append(f"image near-blank (pixel std {std:.2f})")
    if sha256_file(path) != task.image_sha256:
        errors.append("image SHA-256 does not match recorded hash")
    if not errors:
        notes.append(f"image ok ({size[0]}x{size[1]}, std={std:.1f}, sha256 verified)")


def _parse_ground_truth(task: TaskItem, errors: list[str]) -> Any:
    gt = (task.ground_truth or "").strip()
    if not gt:
        errors.append("ground_truth empty")
        return None
    if task.answer_type == AnswerType.NUMBER:
        try:
            v = float(gt)
        except ValueError:
            errors.append(f"ground_truth '{gt}' is not numeric")
            return None
        if not math.isfinite(v):
            errors.append("ground_truth not finite")
            return None
        return v
    if task.answer_type == AnswerType.BOOLEAN:
        if gt not in BOOLEAN_VALUES:
            errors.append(f"boolean ground_truth '{gt}' not in {sorted(BOOLEAN_VALUES)}")
            return None
        return gt
    return gt


def _expect(expected: Any, parsed: Any, answer_type: AnswerType, errors: list[str], notes: list[str]) -> None:
    if parsed is None:
        return
    if answer_type == AnswerType.NUMBER:
        ok = abs(float(expected) - float(parsed)) < 1e-6
    else:
        ok = str(expected) == str(parsed)
    if ok:
        notes.append(f"ground truth independently re-derived: {expected}")
    else:
        errors.append(f"re-derived answer {expected!r} != recorded ground_truth {parsed!r}")


# --------------------------------------------------------------------------- domain oracles
def _check_chart(md: dict[str, Any], errors: list[str]) -> Any:
    labels: list[str] = md["x_labels"]
    series: dict[str, list[float]] = md["series"]
    for name, vals in series.items():
        if len(vals) != len(labels):
            errors.append(f"series '{name}' length mismatch")
            return None
    all_vals = [v for vs in series.values() for v in vs]
    if len(set(all_vals)) != len(all_vals):
        errors.append("chart values are not strictly unique")
    kind, params = md["question_kind"], md["params"]

    if kind in ("argmax", "argmin"):
        vals = series[params["series"]]
        target = max(vals) if kind == "argmax" else min(vals)
        if vals.count(target) != 1:
            errors.append(f"{kind} is not unique")
        return labels[vals.index(target)]
    if kind == "difference":
        va = series[params["series_a"]][labels.index(params["label_a"])]
        vb = series[params["series_b"]][labels.index(params["label_b"])]
        if (params["series_a"], params["label_a"]) == (params["series_b"], params["label_b"]):
            errors.append("difference operands are identical")
        return va - vb
    if kind == "threshold_count":
        pool = [v for s in params["series"] for v in series[s]]
        thr = params["threshold"]
        if thr in pool:
            errors.append("threshold equals a data value (ambiguous)")
        count = sum(1 for v in pool if v > thr)
        if count in (0, len(pool)):
            errors.append("threshold count is degenerate")
        return count
    errors.append(f"unknown chart question kind '{kind}'")
    return None


def _check_graph(md: dict[str, Any], errors: list[str]) -> Any:
    g = nx.DiGraph()
    g.add_nodes_from(md["nodes"])
    for u, v, w in md["edges"]:
        if int(w) <= 0:
            errors.append(f"edge {u}->{v} has non-positive weight")
        g.add_edge(u, v, weight=int(w))
    if not nx.is_directed_acyclic_graph(g):
        errors.append("graph is not a DAG")
    if not 5 <= g.number_of_nodes() <= 9:
        errors.append(f"node count {g.number_of_nodes()} outside 5..9")
    kind, params = md["question_kind"], md["params"]

    if kind == "shortest_path":
        s, t = params["source"], params["target"]
        if not nx.has_path(g, s, t):
            errors.append(f"no path {s}->{t}")
            return None
        dist, _ = nx.single_source_dijkstra(g, s, t, weight="weight")
        return dist
    if kind in ("max_out_degree", "max_in_degree"):
        deg = dict(g.out_degree() if kind == "max_out_degree" else g.in_degree())
        top = max(deg.values())
        winners = [n for n, d in deg.items() if d == top]
        if len(winners) != 1:
            errors.append(f"{kind} is not unique: {winners}")
        return winners[0]
    if kind == "reachability":
        return "Yes" if params["target"] in nx.descendants(g, params["source"]) else "No"
    errors.append(f"unknown graph question kind '{kind}'")
    return None


def _check_document(md: dict[str, Any], errors: list[str]) -> Any:
    items = md["items"]
    names = [it["name"] for it in items]
    if len(set(names)) != len(names):
        errors.append("duplicate item names")
    for it in items:
        if it["qty"] * it["unit_price_cents"] != it["line_total_cents"]:
            errors.append(f"line total mismatch for {it['name']}")
    totals = {it["name"]: it["line_total_cents"] for it in items}
    if len(set(totals.values())) != len(totals):
        errors.append("line totals not unique")
    subtotal = sum(totals.values())
    if subtotal != md["subtotal_cents"]:
        errors.append("subtotal != sum of line totals")
    rate_bp = int(round(float(md["tax_rate_pct"]) * 100))
    tax = (subtotal * rate_bp + 5000) // 10000
    if tax != md["tax_cents"]:
        errors.append("tax amount does not match tax rate")
    if md["true_grand_total_cents"] != subtotal + tax:
        errors.append("true grand total != subtotal + tax")
    printed_matches = md["printed_grand_total_cents"] == md["subtotal_cents"] + md["tax_cents"]
    if md["has_discrepancy"] == printed_matches:
        errors.append("discrepancy flag inconsistent with printed grand total")
    kind, params = md["question_kind"], md["params"]
    if kind != "audit" and md["has_discrepancy"]:
        errors.append("discrepancy injected into a non-audit task")

    if kind == "line_total":
        return totals[params["item"]] / 100
    if kind == "sum_two":
        a, b = params["items"]
        if a == b:
            errors.append("sum_two operands identical")
        return (totals[a] + totals[b]) / 100
    if kind == "max_line":
        return max(totals, key=totals.get)
    if kind == "audit":
        return "Yes" if printed_matches else "No"
    errors.append(f"unknown document question kind '{kind}'")
    return None


ORACLES = {DomainType.CHART: _check_chart, DomainType.GRAPH: _check_graph, DomainType.DOCUMENT: _check_document}


# --------------------------------------------------------------------------- public API
def validate_task(task: TaskItem, base_dir: Optional[Path] = None) -> tuple[bool, list[str]]:
    """Run every gate check. Returns (passed, notes); failing checks are prefixed with 'FAIL:'."""
    errors: list[str] = []
    notes: list[str] = []
    _check_image(task, resolve_image_path(task, base_dir), errors, notes)
    parsed = _parse_ground_truth(task, errors)

    if task.perturbation == PerturbationType.DECEPTIVE_AXIS and task.domain != DomainType.CHART:
        errors.append("deceptive_axis is only defined for charts")
    try:
        expected = ORACLES[task.domain](task.metadata, errors)
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        errors.append(f"metadata invalid: {exc!r}")
        expected = None
    if expected is not None:
        _expect(expected, parsed, task.answer_type, errors, notes)

    return (not errors), notes + [f"FAIL: {e}" for e in errors]


def reproducibility_report(
    generator: BaseTaskGenerator,
    seed: int,
    tmp_dir: Path,
    perturbations: Optional[Iterable[PerturbationType]] = None,
) -> dict[str, Any]:
    """Generate the same seed twice in separate directories and compare answers + pixel hashes."""
    perts = list(perturbations) if perturbations is not None else list(generator.supported_perturbations)
    tmp_dir = Path(tmp_dir)
    run_a = generator.generate_group(seed, perts, tmp_dir / "run_a")
    run_b = generator.generate_group(seed, perts, tmp_dir / "run_b")
    rows = []
    for a, b in zip(run_a, run_b):
        rows.append({
            "task_id": a.task_id,
            "ground_truth_a": a.ground_truth,
            "ground_truth_b": b.ground_truth,
            "sha256_a": a.image_sha256,
            "sha256_b": b.image_sha256,
            "match": a.ground_truth == b.ground_truth and a.image_sha256 == b.image_sha256
                     and a.question == b.question,
        })
    return {
        "domain": generator.domain.value,
        "seed": seed,
        "n_variants": len(rows),
        "all_match": bool(rows) and len(run_a) == len(run_b) and all(r["match"] for r in rows),
        "rows": rows,
    }


def verify_reproducibility(generator: BaseTaskGenerator, seed: int, tmp_dir: Path,
                           perturbations: Optional[Iterable[PerturbationType]] = None) -> bool:
    return reproducibility_report(generator, seed, tmp_dir, perturbations)["all_match"]
