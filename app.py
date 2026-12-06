"""VisForge Streamlit dashboard:  streamlit run app.py"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_env  # noqa: E402
from src.evaluator import (API_KEY_ENV, DEFAULT_MODELS, PROVIDERS, evaluate_dataset, load_attribution,  # noqa: E402
                           load_results, load_summary)

load_env()
from src.factory import TaskFactory, load_dataset, load_manifest  # noqa: E402
from src.generators import get_generator  # noqa: E402
from src.report import build_report  # noqa: E402
from src.schema import DomainType, PerturbationType  # noqa: E402
from src.validators import reproducibility_report, resolve_image_path  # noqa: E402

PERTS = [p.value for p in PerturbationType]
DOMAINS = [d.value for d in DomainType]

st.set_page_config(page_title="VisForge", page_icon="🔬", layout="wide")
st.title("VisForge — Counterfactual Visual Task Factory")
st.caption("One verified ground truth · many controlled renderings · isolate *perception* failures of "
           "vision-language models from *reasoning* failures.")

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Configuration")
    out_text = st.text_input("Dataset directory", "data/streamlit_run")
    data_dir = Path(out_text) if Path(out_text).is_absolute() else ROOT / out_text
    seed = int(st.number_input("Seed", min_value=0, max_value=2**31 - 1, value=42, step=1))
    per_domain = int(st.slider("Tasks (groups) per domain", 1, 20, 4))
    domains = st.multiselect("Domains", DOMAINS, default=DOMAINS)
    perts = st.multiselect("Perturbations", PERTS, default=PERTS,
                           help="'clean' is always included as the counterfactual baseline.")
    st.divider()
    provider = st.selectbox("Vision provider (image benchmark)",
                            [p for p in ["mock", "gemini", "openai", "openrouter", "openai_compat"] if p in PROVIDERS])
    model = st.text_input("Model", DEFAULT_MODELS[provider])
    api_key = ""
    base_url = None
    if provider != "mock":
        env = API_KEY_ENV[provider]
        api_key = st.text_input(f"API key ({env})", value=os.environ.get(env, ""), type="password")
    if provider == "openai_compat":
        base_url = st.text_input("Base URL", os.environ.get("VISFORGE_BASE_URL") or "http://localhost:11434/v1")
    text_provider = st.selectbox("Reasoning-control provider (text only)", ["mock", "sarvam", "none"],
                                 help="Answers each group's question from the exact data as text (no image), "
                                      "separating reasoning failures from perception failures.")
    sarvam_key = ""
    if text_provider == "sarvam":
        sarvam_key = st.text_input("API key (SARVAM_API_KEY)", value=os.environ.get("SARVAM_API_KEY", ""),
                                   type="password")
    max_groups = int(st.number_input("Max groups to evaluate (0 = all)", min_value=0, value=0, step=1))
    st.divider()
    c1, c2 = st.columns(2)
    do_gen = c1.button("1 · Generate", use_container_width=True)
    do_eval = c2.button("2 · Evaluate", use_container_width=True)
    c3, c4 = st.columns(2)
    do_rep = c3.button("3 · Report", use_container_width=True)
    do_all = c4.button("▶ Full run", type="primary", use_container_width=True)


def run_generate() -> None:
    if not domains:
        st.sidebar.error("Select at least one domain.")
        return
    log = st.sidebar.empty()
    with st.spinner("Generating, validating and checking reproducibility..."):
        m = TaskFactory(data_dir, seed=seed, tasks_per_domain=per_domain, domains=domains,
                        perturbations=perts or None, progress_cb=lambda msg: log.caption(msg)).run()
    log.empty()
    st.sidebar.success(f"{m['stats']['tasks_passed']} tasks · pass rate {m['stats']['validation_pass_rate']:.0%} · "
                       f"repro {'MATCH' if m['reproducibility']['all_match'] else 'MISMATCH'}")


def run_evaluate() -> None:
    if not (data_dir / "dataset.jsonl").exists():
        st.sidebar.error("Generate a dataset first.")
        return
    bar = st.sidebar.progress(0.0, text="Evaluating...")
    try:
        s = evaluate_dataset(data_dir, provider=provider, model=model or None, api_key=api_key or None,
                             max_groups=max_groups or None, base_url=base_url,
                             progress_cb=lambda i, n, _r: bar.progress(i / n, text=f"Evaluating {i}/{n}"))
        if text_provider != "none":
            evaluate_dataset(data_dir, provider=text_provider, api_key=sarvam_key or None,
                             max_groups=max_groups or None, modality="text",
                             progress_cb=lambda i, n, _r: bar.progress(i / n, text=f"Text control {i}/{n}"))
    except (ValueError, RuntimeError) as exc:
        st.sidebar.error(str(exc))
        return
    bar.empty()
    st.sidebar.success(f"Accuracy {s['overall_accuracy']:.0%} · flips {s['counterfactual']['flips']}")


def run_report() -> None:
    if not (data_dir / "dataset.jsonl").exists():
        st.sidebar.error("Generate a dataset first.")
        return
    st.sidebar.success(f"Report: {build_report(data_dir).name}")


if do_gen or do_all:
    run_generate()
if do_eval or do_all:
    run_evaluate()
if do_rep or do_all:
    run_report()

# ----------------------------------------------------------------------------- data
if not (data_dir / "dataset.jsonl").exists():
    st.info("No dataset yet. Configure the sidebar and click **▶ Full run** (works offline with the mock provider).")
    st.stop()

manifest = load_manifest(data_dir)
tasks = load_dataset(data_dir)
task_by_id = {t.task_id: t for t in tasks}
results = {r.task_id: r for r in load_results(data_dir)}
summary = load_summary(data_dir)
cf = summary.get("counterfactual", {})
attribution = load_attribution(data_dir)


def pct(v) -> str:
    return "—" if v is None else f"{v:.1%}"


def badge(task_id: str) -> str:
    r = results.get(task_id)
    if r is None:
        return ":gray[not evaluated]"
    return ":green[**PASS**]" if r.is_correct else ":red[**FAIL**]"


tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview & Diagnostics", "🔍 Counterfactual Inspector",
                                  "🚨 Failure Spotlight", "✅ Validation & Reproducibility"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    stats = manifest.get("stats", {})
    repro = manifest.get("reproducibility", {})
    k = st.columns(4)
    k[0].metric("Total tasks", len(tasks), f"{manifest.get('diversity', {}).get('groups', 0)} groups", delta_color="off")
    k[1].metric("Validation pass rate", pct(stats.get("validation_pass_rate")))
    k[2].metric("Reproducibility", "100% MATCH" if repro.get("all_match") else "MISMATCH / not run")
    k[3].metric("Overall accuracy", pct(summary.get("overall_accuracy")))
    k = st.columns(4)
    k[0].metric("Clean accuracy", pct(summary.get("clean_accuracy")))
    k[1].metric("Perturbed accuracy", pct(summary.get("perturbed_accuracy")),
                None if summary.get("accuracy_drop") is None else f"-{summary['accuracy_drop']:.1%}")
    k[2].metric("Counterfactual flip rate", pct(cf.get("flip_rate")))
    k[3].metric("Flips / pairs", f"{cf.get('flips', 0)} / {cf.get('pairs_evaluated', 0)}")

    if attribution:
        st.subheader("Failure attribution — reasoning vs perception vs robustness")
        k = st.columns(4)
        k[0].metric("Text-only reasoning accuracy", pct(attribution["text_accuracy"]))
        k[1].metric("Reasoning failures", attribution["reasoning_failures"],
                    help="Wrong even when given the exact data as text.")
        k[2].metric("Perception failures", attribution["perception_failures"],
                    help="Right from text, wrong on the clean image.")
        k[3].metric("Robustness flips", attribution["robustness_flips"],
                    help="Right on the clean image, wrong on a perturbed variant.")

    if not summary:
        st.info("Run an evaluation to see accuracy diagnostics.")
    else:
        st.caption(f"Provider **{summary['provider']}** · model **{summary['model']}** · "
                   f"{summary['n_results']} of {len(tasks)} tasks evaluated "
                   f"({len({r.group_id for r in results.values()})} groups) · "
                   f"{summary['n_errors']} errors")
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Accuracy heatmap — Domain × Perturbation")
            mat = pd.DataFrame(summary["matrix"]).T.reindex(columns=PERTS)
            mat = mat.reindex([d for d in DOMAINS if d in mat.index])
            st.dataframe(mat.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1, axis=None)
                         .format(lambda v: "n/a" if pd.isna(v) else f"{v:.0%}"), use_container_width=True)
            st.subheader("Perception-failure (flip) rate by perturbation")
            fp = pd.DataFrame(cf.get("by_perturbation", {})).T
            if not fp.empty:
                st.dataframe(fp.style.format({"flip_rate": lambda v: pct(v)}), use_container_width=True)
        with right:
            st.subheader("Clean → stressed accuracy drop")
            rows = {}
            for d, cells in summary["matrix"].items():
                base = cells.get("clean")
                if base is None:
                    continue
                rows[d] = {p: base - v for p, v in cells.items() if p != "clean" and v is not None}
            drop = pd.DataFrame(rows).reindex([p for p in PERTS if p != "clean"])
            st.bar_chart(drop, height=360)
            st.caption("Bar = clean accuracy minus perturbed accuracy (same questions, same answers).")

# ----------------------------------------------------------------------------- tab 2
with tab2:
    groups = sorted({t.group_id for t in tasks}, key=lambda g: (DOMAINS.index(g.split("-")[0]), g))
    gid = st.selectbox("Counterfactual group", groups,
                       format_func=lambda g: f"{g} · {task_by_id[g + '__clean'].sub_type}"
                       if g + "__clean" in task_by_id else g)
    variants = sorted([t for t in tasks if t.group_id == gid], key=lambda t: PERTS.index(t.perturbation.value))
    head = variants[0]
    st.markdown(f"**Question:** {head.question}")
    st.markdown(f"**Verified ground truth:** `{head.ground_truth}` · type `{head.answer_type.value}` · "
                f"difficulty `{head.difficulty}`")
    cols = st.columns(min(3, len(variants)))
    for i, t in enumerate(variants):
        with cols[i % len(cols)]:
            r = results.get(t.task_id)
            st.markdown(f"**{t.perturbation.value}** {badge(t.task_id)}")
            st.image(str(resolve_image_path(t, data_dir)), use_container_width=True)
            if r:
                st.caption(f"Model answer: `{r.predicted_answer}` · {r.latency_ms:.0f} ms"
                           + (f" · error: {r.error}" if r.error else ""))
    with st.expander("Ground-truth metadata (JSON)"):
        st.json(head.metadata)
    with st.expander("Validation notes"):
        for t in variants:
            st.markdown(f"**{t.perturbation.value}**")
            st.write(t.validation_notes)

# ----------------------------------------------------------------------------- tab 3
with tab3:
    events = cf.get("events", [])
    if not events:
        st.info("No counterfactual failures yet (run an evaluation).")
    else:
        f1, f2 = st.columns(2)
        sel_d = f1.multiselect("Domain", sorted({e["domain"] for e in events}),
                               default=sorted({e["domain"] for e in events}))
        sel_p = f2.multiselect("Perturbation", sorted({e["perturbation"] for e in events}),
                               default=sorted({e["perturbation"] for e in events}))
        shown = [e for e in events if e["domain"] in sel_d and e["perturbation"] in sel_p]
        st.caption(f"{len(shown)} perception failures: clean = PASS, perturbed = FAIL, identical ground truth.")
        for e in shown[:40]:
            ct, ptask = task_by_id.get(e["clean_task_id"]), task_by_id.get(e["perturbed_task_id"])
            if not (ct and ptask):
                continue
            with st.container(border=True):
                st.markdown(f"**{e['group_id']}** · {ct.sub_type} · `{e['perturbation']}` — {ct.question}")
                st.markdown(f"Ground truth `{e['ground_truth']}` · clean answer `{e['clean_prediction']}` · "
                            f"perturbed answer :red[`{e['perturbed_prediction']}`]")
                a, b = st.columns(2)
                a.image(str(resolve_image_path(ct, data_dir)), caption="Clean — PASS", use_container_width=True)
                b.image(str(resolve_image_path(ptask, data_dir)), caption=f"{e['perturbation']} — FAIL",
                        use_container_width=True)

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Validation gate")
    stats = manifest.get("stats", {})
    st.dataframe(pd.DataFrame([stats]), use_container_width=True, hide_index=True)
    div = manifest.get("diversity", {})
    if div:
        c = st.columns(3)
        c[0].write("**Sub-types**")
        c[0].json(div.get("groups_by_sub_type", {}))
        c[1].write("**Question kinds**")
        c[1].json(div.get("groups_by_question_kind", {}))
        c[2].write("**Difficulty / answer types**")
        c[2].json({**div.get("groups_by_difficulty", {}), **div.get("groups_by_answer_type", {})})
    if manifest.get("rejections"):
        with st.expander(f"Rejected groups ({len(manifest['rejections'])})"):
            st.json(manifest["rejections"])

    st.subheader("Live reproducibility check")
    st.caption("Re-generates the first admitted group of each domain twice from its seed and compares "
               "ground truth and PNG SHA-256 hashes — and against the stored dataset.")
    if st.button("Run deterministic hash-match check"):
        first = {}
        for t in tasks:
            first.setdefault(t.domain, t.seed)
        rows = []
        with tempfile.TemporaryDirectory() as tmp, st.spinner("Re-rendering..."):
            for dom, s in first.items():
                gen = get_generator(dom)
                stored_perts = [t.perturbation for t in tasks if t.group_id == gen.group_id_for(s)]
                rep = reproducibility_report(gen, s, Path(tmp) / dom.value, stored_perts)
                for r in rep["rows"]:
                    stored = task_by_id.get(r["task_id"])
                    rows.append({"task_id": r["task_id"], "sha256 (run A)": r["sha256_a"][:16] + "…",
                                 "sha256 (run B)": r["sha256_b"][:16] + "…",
                                 "double-run match": r["match"],
                                 "matches dataset": bool(stored and stored.image_sha256 == r["sha256_a"])})
        df = pd.DataFrame(rows)
        ok = bool(df["double-run match"].all() and df["matches dataset"].all())
        (st.success if ok else st.error)(f"{'All' if ok else 'NOT all'} {len(df)} variants reproduced bit-exactly.")
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Downloads")
    d = st.columns(4)
    for col, name, mime in ((d[0], "dataset.jsonl", "application/jsonl"), (d[1], "manifest.json", "application/json"),
                            (d[2], "eval_results.jsonl", "application/jsonl"), (d[3], "report.html", "text/html")):
        path = data_dir / name
        if path.exists():
            col.download_button(f"⬇ {name}", path.read_bytes(), file_name=name, mime=mime, use_container_width=True)
        else:
            col.button(f"{name} (not built)", disabled=True, use_container_width=True)
