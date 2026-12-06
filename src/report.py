"""Self-contained, judge-ready HTML report (no external CSS/JS/CDN)."""

from __future__ import annotations

import base64
import html
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from .evaluator import load_attribution, load_results, load_summary
from .factory import load_dataset, load_manifest
from .schema import EvalResult, PerturbationType, TaskItem
from .validators import resolve_image_path

PERT_ORDER = [p.value for p in PerturbationType]
DOMAIN_ORDER = ["chart", "graph", "document"]

CSS = """
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Helvetica,Arial,sans-serif;background:#f1f5f9;color:#0f172a}
header{background:linear-gradient(120deg,#1e3a8a,#7c3aed);color:#fff;padding:28px 40px}
header h1{margin:0;font-size:28px}header p{margin:6px 0 0;opacity:.9}
main{padding:24px 40px;max-width:1400px;margin:auto}
h2{margin:32px 0 12px;font-size:20px;border-left:5px solid #7c3aed;padding-left:10px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px}
.kpi{background:#fff;border-radius:12px;padding:16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.kpi .v{font-size:26px;font-weight:700}.kpi .l{font-size:12px;color:#475569;text-transform:uppercase;letter-spacing:.04em}
table{border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.08)}
th,td{padding:9px 14px;text-align:center;font-size:14px;border-bottom:1px solid #e2e8f0}th{background:#0f172a;color:#fff}
td.l{text-align:left;font-weight:600}
.card{background:#fff;border-radius:12px;padding:16px;margin-bottom:18px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.pair img{width:100%;border:1px solid #cbd5e1;border-radius:6px}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:700;color:#fff}
.pass{background:#16a34a}.fail{background:#dc2626}.muted{color:#64748b;font-size:13px}
.q{font-weight:600;margin:6px 0}.mono{font-family:Consolas,monospace;font-size:13px}
.ok{color:#16a34a;font-weight:700}.bad{color:#dc2626;font-weight:700}
footer{padding:20px 40px;color:#64748b;font-size:12px}
"""


def _pct(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _heat(v: Optional[float]) -> str:
    if v is None:
        return "background:#e2e8f0;color:#64748b"
    # red (0) -> amber (0.5) -> green (1)
    if v < 0.5:
        r, g = 220, int(60 + 2 * v * 150)
    else:
        r, g = int(220 - (v - 0.5) * 2 * 190), 175
    return f"background:rgb({r},{g},70);color:#fff;font-weight:700"


def _img_b64(path: Path, width: int = 560) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > width:
            im = im.resize((width, int(im.height * width / im.width)), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def _reasoning(raw: str) -> str:
    from .evaluator import _FENCE_RE  # local import keeps the public surface small

    text = raw.strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1)
    try:
        return str(json.loads(text).get("reasoning", ""))
    except (json.JSONDecodeError, AttributeError, ValueError):
        return ""


def _select_spotlight(events: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Round-robin over (domain, perturbation) so the spotlight shows diverse failures."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in events:
        buckets.setdefault((e["domain"], e["perturbation"]), []).append(e)
    keys = sorted(buckets, key=lambda k: (DOMAIN_ORDER.index(k[0]) if k[0] in DOMAIN_ORDER else 9,
                                          PERT_ORDER.index(k[1])))
    out: list[dict[str, Any]] = []
    while len(out) < limit and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(out) < limit:
                out.append(buckets[k].pop(0))
    return out


def build_report(data_dir: Path | str, out_path: Optional[Path | str] = None, spotlight_limit: int = 9) -> Path:
    data_dir = Path(data_dir)
    out_path = Path(out_path) if out_path else data_dir / "report.html"
    manifest = load_manifest(data_dir)
    tasks: dict[str, TaskItem] = {t.task_id: t for t in load_dataset(data_dir)}
    results: dict[str, EvalResult] = {r.task_id: r for r in load_results(data_dir)}
    summary = load_summary(data_dir)
    stats = manifest.get("stats", {})
    repro = manifest.get("reproducibility", {})
    cf = summary.get("counterfactual", {})

    repro_txt = ("100% MATCH" if repro.get("all_match") else
                 ("MISMATCH" if repro.get("checked") else "not run"))
    n_groups = manifest.get("diversity", {}).get("groups", "n/a")
    eval_groups = len({r.group_id for r in results.values()})
    kpis = [
        ("Total Tasks", str(len(tasks))),
        ("Counterfactual Groups", str(n_groups)),
        ("Validation Pass Rate", _pct(stats.get("validation_pass_rate"))),
        ("Reproducibility Hash Match", repro_txt),
        ("Tasks Evaluated", f"{len(results)} ({eval_groups} groups)" if results else "0"),
        ("Overall Accuracy", _pct(summary.get("overall_accuracy"))),
        ("Clean Accuracy", _pct(summary.get("clean_accuracy"))),
        ("Perturbed Accuracy", _pct(summary.get("perturbed_accuracy"))),
        ("Counterfactual Flip Rate", _pct(cf.get("flip_rate"))),
    ]
    parts: list[str] = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>VisForge Report</title><style>", CSS, "</style></head><body>",
        "<header><h1>VisForge &mdash; Counterfactual Visual Task Factory</h1>",
        f"<p>Provider: <b>{html.escape(str(summary.get('provider', 'not evaluated')))}</b> &middot; "
        f"Model: <b>{html.escape(str(summary.get('model', '-')))}</b> &middot; "
        f"Seed: <b>{manifest.get('config', {}).get('seed', '-')}</b></p></header><main>",
        "<h2>Executive Summary</h2><div class='kpis'>",
    ]
    parts += [f"<div class='kpi'><div class='v'>{html.escape(v)}</div><div class='l'>{html.escape(l)}</div></div>"
              for l, v in kpis]
    parts.append("</div>")
    parts.append(
        "<p class='muted'>A <b>counterfactual flip</b> is a group where the model answers the clean image "
        "correctly but fails a perturbed rendering of the <i>same</i> data with the <i>same</i> verified answer. "
        "Because the reasoning required is identical, each flip isolates a visual perception failure.</p>"
    )

    attribution = load_attribution(data_dir)
    if attribution:
        text_s = load_summary(data_dir, modality="text")
        parts.append(
            "<h2>Failure Attribution &mdash; Reasoning vs Perception vs Robustness</h2>"
            f"<p class='muted'>Text-only control: <b>{html.escape(str(text_s.get('provider', '-')))}</b> / "
            f"<b>{html.escape(str(text_s.get('model', '-')))}</b> answered each group's question from the exact "
            "underlying data given as text (no image).</p>"
            "<table><tr><th>Domain</th><th>Groups</th><th>Reasoning failures<br><small>wrong even from text</small></th>"
            "<th>Perception failures<br><small>text right, clean image wrong</small></th>"
            "<th>Robustness flips<br><small>clean right, perturbed wrong</small></th></tr>")
        for d, v in attribution["by_domain"].items():
            parts.append(f"<tr><td class='l'>{d}</td><td>{v.get('groups', 0)}</td><td>{v.get('reasoning_failures', 0)}</td>"
                         f"<td>{v.get('perception_failures', 0)}</td><td>{v.get('robustness_flips', 0)}</td></tr>")
        parts.append(f"<tr><td class='l'><b>total</b></td><td>{attribution['groups']}</td>"
                     f"<td>{attribution['reasoning_failures']}</td><td>{attribution['perception_failures']}</td>"
                     f"<td>{attribution['robustness_flips']}</td></tr></table>"
                     f"<p class='muted'>Text-only reasoning accuracy: <b>{_pct(attribution['text_accuracy'])}</b>.</p>")

    # Heatmap
    matrix = summary.get("matrix", {})
    supported = manifest.get("config", {}).get("supported_perturbations_by_domain", {})
    if matrix:
        parts.append("<h2>Accuracy Heatmap (Domain &times; Perturbation)</h2><table><tr><th>Domain</th>")
        parts += [f"<th>{p}</th>" for p in PERT_ORDER] + ["<th>Flip rate</th></tr>"]
        for d in [d for d in DOMAIN_ORDER if d in matrix]:
            parts.append(f"<tr><td class='l'>{d}</td>")
            for p in PERT_ORDER:
                v = matrix[d].get(p)
                label = _pct(v) if v is not None else ("n/a" if p not in supported.get(d, PERT_ORDER) else "-")
                parts.append(f"<td style='{_heat(v)}'>{label}</td>")
            parts.append(f"<td>{_pct(cf.get('by_domain', {}).get(d, {}).get('flip_rate'))}</td></tr>")
        parts.append("</table>")

        parts.append("<h2>Perception Failure Rate by Perturbation</h2><table>"
                     "<tr><th>Perturbation</th><th>Accuracy</th><th>Pairs (clean passed)</th>"
                     "<th>Flips</th><th>Flip rate</th></tr>")
        by_p = summary.get("by_perturbation", {})
        for p in PERT_ORDER:
            if p not in by_p:
                continue
            c = cf.get("by_perturbation", {}).get(p, {})
            parts.append(f"<tr><td class='l'>{p}</td><td style='{_heat(by_p[p]['accuracy'])}'>"
                         f"{_pct(by_p[p]['accuracy'])}</td><td>{c.get('pairs', '-')}</td>"
                         f"<td>{c.get('flips', '-')}</td><td>{_pct(c.get('flip_rate'))}</td></tr>")
        parts.append("</table>")
    else:
        parts.append("<p class='muted'>No evaluation results yet. Run <code>python cli.py evaluate</code>.</p>")

    # Spotlight
    events = cf.get("events", [])
    if events:
        parts.append(f"<h2>Visual Failure Spotlight ({len(events)} flips total)</h2>")
        for e in _select_spotlight(events, spotlight_limit):
            ct, pt_ = tasks.get(e["clean_task_id"]), tasks.get(e["perturbed_task_id"])
            cr, pr = results.get(e["clean_task_id"]), results.get(e["perturbed_task_id"])
            if not (ct and pt_ and cr and pr):
                continue
            parts.append(
                f"<div class='card'><div class='muted'>{html.escape(e['group_id'])} &middot; {ct.domain.value} "
                f"&middot; {html.escape(ct.sub_type)} &middot; difficulty {ct.difficulty}</div>"
                f"<div class='q'>Q: {html.escape(ct.question)}</div>"
                f"<div>Verified ground truth: <span class='ok mono'>{html.escape(ct.ground_truth)}</span></div>"
                "<div class='pair'>"
                f"<div><span class='badge pass'>CLEAN &mdash; PASSED</span> "
                f"<span class='mono'>answer: {html.escape(str(cr.predicted_answer))}</span>"
                f"<img alt='clean' src='data:image/png;base64,{_img_b64(resolve_image_path(ct, data_dir))}'></div>"
                f"<div><span class='badge fail'>{html.escape(pt_.perturbation.value.upper())} &mdash; FAILED</span> "
                f"<span class='mono bad'>answer: {html.escape(str(pr.predicted_answer))}</span>"
                f"<img alt='perturbed' src='data:image/png;base64,{_img_b64(resolve_image_path(pt_, data_dir))}'>"
                f"<div class='muted'>Model reasoning: {html.escape(_reasoning(pr.raw_response))}</div></div>"
                "</div></div>"
            )

    # Dataset & validation
    div = manifest.get("diversity", {})
    parts.append("<h2>Dataset Composition &amp; Validation Gate</h2><table><tr><th>Metric</th><th>Value</th></tr>")
    rows = [
        ("Groups attempted / admitted / rejected",
         f"{stats.get('groups_attempted', '-')} / {stats.get('groups_admitted', '-')} / {stats.get('groups_rejected', '-')}"),
        ("Tasks generated / passed / rejected",
         f"{stats.get('tasks_generated', '-')} / {stats.get('tasks_passed', '-')} / {stats.get('tasks_rejected', '-')}"),
        ("Sub-types", json.dumps(div.get("groups_by_sub_type", {}))),
        ("Question kinds", json.dumps(div.get("groups_by_question_kind", {}))),
        ("Difficulty", json.dumps(div.get("groups_by_difficulty", {}))),
        ("Answer types", json.dumps(div.get("groups_by_answer_type", {}))),
        ("Unique questions / answers", f"{div.get('unique_questions', '-')} / {div.get('unique_answers', '-')}"),
    ]
    for dom, info in repro.get("per_domain", {}).items():
        ok = info.get("double_run_match") and info.get("matches_dataset")
        rows.append((f"Reproducibility [{dom}] seed {info.get('seed')}",
                     f"{info.get('variants_checked')} variants re-rendered twice: "
                     f"{'identical SHA-256 + ground truth' if ok else 'MISMATCH'}"))
    parts += [f"<tr><td class='l'>{html.escape(k)}</td><td class='mono'>{html.escape(str(v))}</td></tr>" for k, v in rows]
    parts.append("</table>")
    parts.append("</main><footer>Generated by VisForge &middot; deterministic, validated, counterfactual visual "
                 "evaluation suites &middot; Innodata AI Hackathon, Challenge 02</footer></body></html>")

    out_path.write_text("".join(parts), encoding="utf-8")
    return out_path
