# VisForge — Build Plan (Innodata AI Hackathon · Challenge 02: Visual Task Factory)

> Deadline: **6 Dec 2026, 11:59 PM IST**. Work is time-boxed so a complete, working submission exists early;
> polish is layered on afterwards.

## 1. Challenge recap (from the event page)

| Requirement from Challenge 02 | How VisForge satisfies it |
|---|---|
| Pipeline that generates synthetic images + visual questions | 3 domain generators (charts, DAGs, invoices) × 4–5 controlled perturbations, all from one seed |
| Verified answers to evaluate model responses | Ground truth computed from the generating data, then **independently re-derived** by the validation gate (separate code path) |
| Testing framework revealing where multimodal AI succeeds/struggles | Multi-provider VLM evaluator + automated grader + **counterfactual flip analysis** (clean PASS → perturbed FAIL = perception failure) |

**Submission must include** (FAQ): source code, setup instructions, sample outputs, validation evidence,
brief technical explanation, walkthrough video → see §6.

## 2. Evaluation criteria → design decisions

| Criterion (weight) | What we build to score it | Evidence shipped |
|---|---|---|
| Working Implementation (25%) | `python cli.py demo` runs offline end-to-end (mock VLM); Streamlit dashboard; real Gemini/OpenAI/OpenRouter adapters | `samples/demo_run/` outputs, pytest log |
| Accuracy & Validation (25%) | Validation gate: image integrity (exists, RGB, ≥400×300, std>5, SHA match), answer parses per type, domain invariants re-derived independently (unique argmax, path exists, invoice math), double-generation hash reproducibility; failed groups rejected & retried with a new sub-seed | `manifest.json` (pass/reject counts, repro status), `VALIDATION.md` |
| Meaningful Variation (20%) | 3 domains, 11 sub-types, 12 question kinds, 3 difficulty tiers, 5 perturbations; counterfactual variants share **identical** ground truth so variation is *controlled* | Diversity stats in manifest (sub-type / question-kind / difficulty / answer-type distributions, unique answers) |
| Originality & Engineering (15%) | Counterfactual task suites isolate perception vs reasoning failures; deterministic pixel hashes; pure-pip, no system binaries; Pydantic schemas; typed modular code | README architecture section |
| Practical Impact & Clarity (15%) | Judge-ready self-contained `report.html` (KPIs, heatmap, failure spotlight), dashboard, concise README | `report.html`, screenshots section |

## 3. Spec review — updates applied to the original brief

1. **Perturbation applicability**: `deceptive_axis` only exists for charts; factory filters per-domain
   `supported_perturbations` and records this in the manifest.
2. **`clean` is mandatory**: always generated even if not selected — counterfactual analysis needs a baseline.
3. **Exact readability**: chart bars/points carry value labels (exact numeric answers must be visually
   recoverable on the clean image); graph edge-label positions are chosen to avoid collisions; threshold values
   never equal any data value; chart values have a minimum gap (no visual ties).
4. **Determinism**: matplotlib renders through `FigureCanvasAgg` → NumPy → Pillow PNG (no timestamp metadata);
   all randomness from `numpy.random.default_rng(seed)` with sub-seeds via SHA-256 (`derive_seed`), never
   Python `hash()`. Hashes are reproducible for identical library versions (versions recorded in manifest).
5. **Independent oracle**: validators recompute every answer from `metadata` using separate code, so a generator
   bug cannot silently produce a wrong label.
6. **Invoice math in integer cents**, tax rounded half-up — no float drift.
7. **Booleans** stored as `"Yes"`/`"No"`; grader accepts yes/true/1 and no/false/0.
8. **API cost control**: `--max-groups` evaluates complete counterfactual groups only; retries with backoff on 429/5xx;
   keys only from env/UI input, never written to disk.
9. **Group integrity**: if any variant of a group fails validation, the whole group is rejected and regenerated.
10. **Submission artifacts** added: `samples/` (demo outputs), `VALIDATION.md` (test + reproducibility evidence).

## 4. Architecture

```mermaid
flowchart TD
    S(["seed"]) --> B["Generator.build_spec<br/>data + question + ground truth + metadata"]
    B --> C0["render: clean"]
    B --> C1["render: deceptive_axis (charts only)"]
    B --> C2["render: visual_clutter"]
    C0 --> C3["perturb: low_contrast_noise"]
    C0 --> C4["perturb: rotation_skew"]
    C0 & C1 & C2 & C3 & C4 --> V{"validation gate<br/>integrity + independent re-derivation<br/>(same ground truth, same group_id)"}
    V -- "reject" --> RS["retry sub-seed"] --> B
    V -- "pass" --> D[("dataset.jsonl + images/ + manifest.json<br/>+ double-run hash check")]
    D --> E["Evaluator: gemini · openai · openrouter · openai_compat · sarvam (text) · mock"]
    E --> X["JSON extraction → grader"]
    X --> CF["counterfactual analysis (clean PASS ∧ perturbed FAIL)<br/>+ 3-layer attribution → eval_summary.json"]
    CF --> R["report.html / Streamlit dashboard"]
```

## 5. Module checklist

| File | Contents |
|---|---|
| `src/schema.py` | `DomainType`, `PerturbationType`, `AnswerType`, `TaskItem`, `EvalResult` (Pydantic v2) |
| `src/generators/base.py` | `BaseTaskGenerator`, `GroupSpec`, `derive_seed`, `save_png` (metadata-free), `sha256_file` |
| `src/generators/charts.py` | `bar_chart`, `grouped_bar`, `line_chart`; argmax/argmin/difference/threshold_count; clean/deceptive/clutter renders |
| `src/generators/graphs.py` | Layered DAG (5–9 nodes, adjacent-layer edges, barycenter ordering); shortest path / max in-out degree / reachability |
| `src/generators/documents.py` | Pillow invoices; line total / sum of two / max line / audit (50% injected discrepancy); stamps, scan lines, borders |
| `src/perturbations.py` | `apply_low_contrast_noise` (contrast↓, tint, Gaussian + speckle, JPEG q=35), `apply_rotation_skew` (±4–7°, keystone, crop) |
| `src/validators.py` | `validate_task`, `reproducibility_report`, `verify_reproducibility` |
| `src/factory.py` | `TaskFactory` (retry, stats, diversity, repro check, jsonl + manifest) |
| `src/evaluator.py` | Providers, prompt, JSON extractor, grader, counterfactual analysis, summary |
| `src/report.py` | Self-contained HTML report with base64 spotlight images |
| `cli.py` | `generate`, `evaluate`, `report`, `demo` |
| `app.py` | Streamlit: Overview & Diagnostics, Counterfactual Inspector, Failure Spotlight, Validation & Reproducibility |
| `tests/test_factory.py` | Generators valid, reproducibility, grader edge cases, extractor, gate rejects corruption, end-to-end |

## 6. Submission package (Participant Guide, Track 2)

| Deliverable | Where |
|---|---|
| Runnable source code + setup instructions | repo + README Quickstart + `Dockerfile` / `requirements-lock.txt` |
| Sample outputs (generated tasks + model findings) | `samples/demo_run/`, `samples/live_gemini/` (real Gemini + text control), README §6 |
| Validation evidence | `VALIDATION.md`, `samples/validation_logs/` (pytest log, demo log, `mutation_report.json`) |
| Technical explanation | `TECHNICAL.md` (design, assumptions, reused components, models, variation, declared tools) |
| Walkthrough demo video | recorded separately (script: TECHNICAL.md §9) |

## 7. Time-boxed execution

```mermaid
flowchart LR
    P1["P1 schema · generators · perturbations ✅"] --> P2["P2 validators · factory ✅"] --> P3["P3 evaluator · report ✅"] --> P4["P4 cli · tests ✅"] --> P5["P5 Streamlit ✅"] --> P6["P6 docs · samples ✅"] --> P7["P7 live Gemini + Sarvam ✅"] --> P8["P8 Docker · mutation testing · TECHNICAL.md ✅"] --> P9["P9 demo video ☐"]
```

| Phase | Deliverable | Status |
|---|---|---|
| P1 | schema, base, perturbations, 3 generators | ✅ |
| P2 | validators, factory | ✅ |
| P3 | evaluator (mock + REST), report | ✅ |
| P4 | cli, tests → `pytest` green, `cli.py demo` green | ✅ |
| P5 | Streamlit app + smoke test | ✅ |
| P6 | README, VALIDATION.md, samples/ | ✅ |
| P7 | Live Gemini image run + Sarvam/Gemini text control, findings in README | ✅ |
| P8 | Dockerfile (verified in Linux container), mutation testing 13/13, TECHNICAL.md, logs | ✅ |
| P9 | Walkthrough demo video | ☐ (author records) |
