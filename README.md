# VisForge — Counterfactual Visual Task Factory

**Innodata AI Hackathon 2026 · Challenge 02: Visual Task Factory**

> When a VLM gets a chart question wrong, is it a *reasoning* failure or a *seeing* failure?
> VisForge answers this by construction.

## 1. Problem statement

VLM benchmarks usually ask one question about one image. When the model fails, you can't tell
whether it misread the pixels or misreasoned about correctly perceived content. Hand-made benchmarks
are also small and expensive, can't be reproduced, and often have wrong or ambiguous answer keys.

## 2. Core idea: counterfactual task suites

From **one deterministic data seed**, VisForge renders a **Clean Baseline** plus several **Controlled
Perturbation** variants. All of them share the **exact same independently verified ground truth**:

```mermaid
flowchart LR
    S(["seed"]) --> D["data spec<br/>values · DAG · invoice cents"]
    D --> GT[["ground truth<br/>computed ONCE from data<br/>numpy · networkx · integer cents"]]
    D --> C0["clean<br/>crisp, zero-based axis"]
    D --> C1["deceptive_axis<br/>truncated y-axis · charts"]
    D --> C2["visual_clutter<br/>watermark · decoys · stamps"]
    C0 --> C3["low_contrast_noise<br/>faded · noise · JPEG q=35"]
    C0 --> C4["rotation_skew<br/>±4–7° tilt · perspective"]
    GT -. "same answer for every variant" .-> C0 & C1 & C2 & C3 & C4
```

If a model **passes the clean variant but fails a perturbed one** (a *counterfactual flip*),
the only thing that changed is the rendering. The failure is therefore isolated to **visual perception**.

**Three-layer failure attribution.** VisForge also serialises each group's data as plain text and runs it
through a **text-only reasoning control** (for example, Sarvam `sarvam-105b`). Every error then falls into one of three layers:

| Layer | Text control | Clean image | Perturbed image | Meaning |
|---|---|---|---|---|
| Reasoning failure | ✗ | – | – | the model can't solve the problem even with exact data |
| Perception failure | ✓ | ✗ | – | it can reason, but can't *read* the visual |
| Robustness failure | ✓ | ✓ | ✗ | it reads clean visuals, but breaks under realistic degradation |

```mermaid
flowchart TD
    G["counterfactual group"] --> T{"text-only control<br/>correct?"}
    T -- "no" --> R["🧠 Reasoning failure"]
    T -- "yes" --> CI{"clean image<br/>correct?"}
    CI -- "no" --> P["👁️ Perception failure"]
    CI -- "yes" --> PV{"every perturbed<br/>variant correct?"}
    PV -- "no" --> F["⚡ Robustness flip<br/>(one per failing variant)"]
    PV -- "yes" --> OK["✅ Fully robust"]
```

| Domain | Sub-types | Question kinds (answer type) | Perturbations |
|---|---|---|---|
| Charts (matplotlib) | bar, grouped bar, line | argmax / argmin (string), difference (number), count above threshold (number) | all 5 |
| Graphs (networkx DAGs) | layered service architectures, 5–9 nodes | shortest weighted path (number), max in/out-degree (string), reachability (boolean) | clean, clutter, noise, skew |
| Documents (Pillow invoices) | itemized invoices | line total, sum of two lines (number), highest line (string), **audit with 50% injected discrepancies** (boolean) | clean, clutter, noise, skew |

## 3. Architecture

```mermaid
flowchart TD
    UI["cli.py / app.py"] --> F["src/factory.py<br/>TaskFactory"]
    F --> GEN["src/generators/<br/>charts · graphs · documents<br/>BaseTaskGenerator: build_spec → render → PNG + SHA-256"]
    GEN --> PERT["src/perturbations.py<br/>low_contrast_noise · rotation_skew"]
    PERT --> VAL{"src/validators.py<br/>validation gate<br/>image + answer + independent oracle"}
    GEN --> VAL
    VAL -- "reject group" --> RETRY["retry with derived sub-seed"] --> GEN
    VAL -- "admit" --> DS[("data/run/<br/>images/*.png · dataset.jsonl<br/>manifest.json")]
    DS --> EV["src/evaluator.py"]
    EV --> IMG["image modality<br/>gemini · openai · openrouter · openai_compat · mock"]
    EV --> TXT["text modality (reasoning control)<br/>sarvam · any provider"]
    IMG & TXT --> GR["JSON extraction → grader"]
    GR --> CF["counterfactual flips<br/>+ 3-layer failure attribution"]
    CF --> OUT[("eval_results.jsonl · eval_summary.json<br/>text_eval_*.json(l)")]
    OUT --> REP["src/report.py → report.html<br/>KPIs · heatmap · failure spotlight"]
    OUT --> DASH["app.py Streamlit dashboard"]
```

**Determinism.** Every random choice uses `numpy.random.Generator` seeded through
`derive_seed(...)` (SHA-256, never Python `hash()`). Images are rasterised with the Agg backend and
saved through Pillow with no metadata, so the PNG bytes, and therefore their SHA-256, are identical
across runs and processes. A test runs generation under two different `PYTHONHASHSEED` values to
check this.

**Validation gate (`src/validators.py`).** A task is admitted only if all of these pass:
1. Image integrity: the file exists, decodes as RGB, is at least 400×300, is not blank (pixel std > 5) and its SHA-256 matches the record.
2. The answer is non-empty and parses as its declared `answer_type`.
3. An **independent oracle** re-derives the answer from `metadata`:
   - Charts: argmax/argmin must be strictly unique, and thresholds must not equal any data value.
   - Graphs: Dijkstra cost and reachability are recomputed, the graph must be acyclic, and the max degree must be unique.
   - Invoices: all arithmetic is recomputed in integer cents, line totals must be unique, and an audit task's label must agree with the printed vs. true total.
4. **Reproducibility:** one group per domain is generated twice in fresh directories. Both its answers and its image hashes must match each other and match the stored dataset.

If any variant fails, the whole counterfactual group is rejected and regenerated with a derived sub-seed.

## 4. Mapping to the Innodata evaluation criteria

| Criterion (weight) | How VisForge addresses it |
|---|---|
| **Working Implementation (25%)** | `python cli.py demo` runs generate → validate → reproducibility → evaluate → HTML report offline in one command. It ships with a Streamlit dashboard, real Gemini/OpenAI/OpenRouter REST clients, 43 passing tests, a 100% mutation score and a Dockerfile for a clean judge environment. |
| **Accuracy & Validation (25%)** | Ground truth comes from the data, not from the pixels. Independent oracles enforce uniqueness, so there are no ties or ambiguity. Rejected groups are regenerated. Bit-exact SHA-256 reproducibility is checked on every run and recorded in `manifest.json`. The grader is tolerance-aware (`$`, `,`, `%`, Yes/No/true/1). |
| **Meaningful Variation (20%)** | There are 3 domains, 11 sub-types, 12 question kinds, 3 answer types and 3 difficulty levels. Five perturbation axes each target a distinct perception skill: scale reading, distractor suppression, low-SNR reading and geometric robustness. |
| **Originality & Engineering (15%)** | The counterfactual design separates **perception** failures from **reasoning** failures, and the flip rate is reported per domain × perturbation. The rest is engineering: pure pip, no system binaries, typed Pydantic v2 schema, and a modular generator ABC that is easy to extend. |
| **Practical Impact & Clarity (15%)** | Model builders get a targeted robustness diagnosis ("your model fails truncated axes 33% of the time it otherwise answers correctly"). The judge-ready `report.html` and dashboard include side-by-side failure spotlights. |

### Submission deliverables (Participant Guide → where to find them)

| Deliverable | Location |
|---|---|
| Runnable source code + setup | this repo · §5 Quickstart · `Dockerfile` (pinned `requirements-lock.txt`) |
| Sample outputs (tasks + model findings) | `samples/demo_run/` (78 tasks, 18 groups) · `samples/live_gemini/` (real Gemini + text control) · §6 |
| Validation evidence | [VALIDATION.md](VALIDATION.md) · `samples/validation_logs/` (pytest log, demo log, mutation report) |
| Mutation testing | `python mutation_test.py`: 13/13 deliberate bugs caught |
| Technical explanation | [TECHNICAL.md](TECHNICAL.md): design, assumptions, reused components, models, variation, declared tools |
| Walkthrough demo video | submitted separately (script in TECHNICAL.md §9) |

## 5. Quickstart

Requires Python 3.10+ and pip packages only (no graphviz, cairo or poppler). Docker is optional:

```bash
docker build -t visforge .  &&  docker run --rm visforge                 # tests + full offline demo
docker run --rm --env-file .env visforge sh -c "python cli.py demo && python cli.py evaluate --data data/demo --provider gemini --max-groups 6"
docker run --rm -p 8501:8501 visforge streamlit run app.py --server.address 0.0.0.0
```

Without Docker:

```bash
pip install -r requirements.txt

# Full offline pipeline (mock VLM): generate -> validate -> repro check -> evaluate -> report
python cli.py demo                       # outputs in data/demo/, open data/demo/report.html

# Step by step
python cli.py generate --out data/run1 --per-domain 5 --seed 42
python cli.py evaluate --data data/run1 --provider mock
python cli.py report   --data data/run1

# API keys: copy .env.example to .env and fill in what you have (.env is git-ignored;
# real environment variables win over .env; --api-key overrides both)
copy .env.example .env                   # cp on Linux/macOS

# Real VLMs (image benchmark)
python cli.py evaluate --data data/run1 --provider gemini      # gemini-flash-lite-latest (GEMINI_API_KEY)
python cli.py evaluate --data data/run1 --provider openai      # gpt-4o-mini       (OPENAI_API_KEY)
python cli.py evaluate --data data/run1 --provider openrouter  # openai/gpt-4o-mini (OPENROUTER_API_KEY)
python cli.py evaluate --data data/run1 --provider openai_compat --model qwen2.5vl:7b \
       --base-url http://localhost:11434/v1                    # local Ollama/vLLM, no key, no cost

# Reasoning control (text only, one call per group) -> enables failure attribution
python cli.py evaluate --data data/run1 --provider sarvam      # sarvam-105b (SARVAM_API_KEY), text modality
#   --model <name>   override model      --max-groups N   evaluate first N complete groups
#   --sleep 1.0      throttle for free-tier rate limits     --modality text|image
python cli.py report --data data/run1                          # report now includes the attribution table

# Dashboard
streamlit run app.py

# Tests and mutation testing (proves the tests catch 13 deliberately broken implementations)
python -m pytest -q
python mutation_test.py
```

Options: `--domains chart graph document` and `--perturbations clean deceptive_axis visual_clutter low_contrast_noise rotation_skew`.
`clean` is always included because it is the counterfactual anchor.

**Outputs**

| File | Contents |
|---|---|
| `images/*.png` | rendered variants, named `<domain>-<groupseed>__<perturbation>.png` |
| `dataset.jsonl` | one `TaskItem` per line: question, ground truth, answer type, tolerance, image SHA-256, full metadata, validation notes |
| `manifest.json` | config, gate stats, reproducibility hashes, diversity breakdown, environment versions |
| `eval_results.jsonl` / `eval_summary.json` | per-task predictions and grades, accuracy matrix, counterfactual flips |
| `report.html` | self-contained judge report |

## 6. Sample findings (bundled run: `samples/demo_run/`)

The bundled run used seed 42 with 6 groups per domain, giving **78 tasks in 18 counterfactual groups**.

| Metric | Value |
|---|---|
| Validation pass rate | **100%** (78/78, 0 rejected) |
| Reproducibility hash match | **MATCH** (all 3 domains, double run + stored dataset) |
| Overall accuracy (mock VLM) | 78.2% |
| Clean accuracy / perturbed accuracy | 100.0% / 71.7% |
| Counterfactual flip rate | **28.3%** (17 of 60 clean-pass pairs) |
| **Text-only reasoning control (real Sarvam `sarvam-105b`)** | **100% (18/18 groups, 0 errors)**: 0 reasoning failures, so every image-side error is perception or robustness |
| Flip rate by perturbation | deceptive_axis 33.3% · low_contrast_noise 27.8% · rotation_skew 27.8% · visual_clutter 27.8% |
| Accuracy by domain | chart 76.7% · document 87.5% · graph 70.8% |

> ✅ The reasoning-control row is a **live Sarvam API run**. An independent LLM re-derived all 18 answers from the raw data and agreed with the answer key, which cross-checks that the ground truth is correct and every question is well-posed.
>
> ⚠️ The image-side accuracy numbers come from the **`mock` provider**. It is a deterministic simulator calibrated to
> typical VLM degradation (about 92% clean, 65–75% perturbed), so the pipeline and dashboard work with zero
> API credits. To get real model findings, run with `--provider gemini|openai|openrouter`; the
> analysis is the same.

**Where to look:** open `samples/live_gemini/report.html` (real Gemini run) or `samples/demo_run/report.html` in any browser.
Each report is self-contained, with KPI cards, the domain × perturbation heatmap, the failure attribution table, and
side-by-side clean (PASS) vs. perturbed (FAIL) images.

### Live findings — real APIs (`samples/live_gemini/`)

`python cli.py evaluate --data data/live --provider gemini --max-groups 6` covered 26 image calls, balanced across
the 3 domains, plus a same-model text control (`--modality text`). Model: **`gemini-flash-lite-latest`** (free tier).

| Metric | Value |
|---|---|
| Overall / clean / perturbed accuracy | 76.9% / 83.3% / 75.0% |
| Counterfactual flips | 2 of 17 clean-pass pairs (11.8%): `low_contrast_noise` 1/5, `rotation_skew` 1/5 |
| Same-model text control | 83.3% (5/6) |
| Attribution | 1 reasoning failure · 1 perception/modality failure · 2 robustness flips · 2 fully robust groups |

**Spotlight 1: visual verification hallucination (invoice audit, injected discrepancy).**
Given the invoice **as text**, Gemini answers *"No — 8,603.00 + 430.15 = 9,033.15, which does not match 9,010.25"* ✅.
Given the **image** (in all 4 variants), it quotes the same three numbers and answers *"Yes, the subtotal plus tax equals
the printed grand total"* ❌. The model reads correctly and can do the math, but in the image setting it rubber-stamps the document.
For invoice-automation use cases, this is exactly the failure that matters.

**Spotlight 2: robustness flips.**
- Chart, threshold count: correct on the clean chart (2), wrong under low contrast + noise (3).
- Invoice, sum of two line items: correct on the clean scan ($1,222.50), but on the rotated phone-scan it reads the wrong rows
  and answers $8,920.78.

**Spotlight 3: reverse case.** Text-only, Gemini mis-summed one graph's shortest path (20 vs 16) but got it right from
the image. The attribution reports this honestly as a reasoning error, not a perception error.

**Answer-key cross-check:** Sarvam `sarvam-105b`, given text only, scored 18/18 on the full demo set (`samples/demo_run/`).

## 7. Repository layout

```
visforge/
├── cli.py                 # generate | evaluate | report | demo
├── app.py                 # Streamlit dashboard (4 tabs)
├── src/
│   ├── schema.py          # Pydantic v2: TaskItem, EvalResult, enums
│   ├── generators/        # base.py (ABC, hashing), charts.py, graphs.py, documents.py
│   ├── perturbations.py   # seeded low-contrast+noise+JPEG, rotation+perspective
│   ├── validators.py      # validation gate, oracles, reproducibility
│   ├── factory.py         # TaskFactory: retries, dataset.jsonl, manifest.json
│   ├── evaluator.py       # providers, JSON extraction, grader, counterfactual + failure attribution
│   ├── config.py          # dependency-free .env loader
│   └── report.py          # self-contained report.html
├── tests/test_factory.py  # 43 pytest cases (incl. HTTP-mocked provider wiring)
├── mutation_test.py       # mutation harness: 13 deliberate bugs, all must be caught
├── Dockerfile             # pinned clean environment (requirements-lock.txt)
├── samples/demo_run/      # `python cli.py demo` outputs + live Sarvam answer-key cross-check
├── samples/live_gemini/   # live Gemini image run + same-model text control
├── samples/validation_logs/ # pytest log, demo log, mutation report
├── PLAN.md                # build plan and criteria mapping
├── TECHNICAL.md           # design decisions, assumptions, reused components, models, tools declared
└── VALIDATION.md          # validation evidence
```

## 8. Design decisions and edge cases

**Why there is no LangGraph or agent framework.** VisForge is a *benchmark*. Its job is to produce
answers that are **deterministic and verifiable**, so every stage is a plain, typed, testable function:

```mermaid
flowchart LR
    A["generate<br/>(seeded)"] --> B["validate<br/>(oracles)"] --> C["gate / retry"] --> D["reproducibility<br/>double-run hash"] --> E["evaluate<br/>(providers)"] --> F["grade"] --> G["attribute"] --> H["report"]
```

An LLM agent graph would put non-determinism and hidden state into the part that must be exact, the ground truth.
LLMs appear only as the **systems under test**, behind one small `Provider` interface
(`answer(task, image_bytes | None, prompt)`). Adding a model takes about 15 lines. The pipeline is still an explicit
staged architecture: a generator ABC, a validation gate with retry, a provider strategy and separate analysis and report layers.

**Edge cases handled**

| Area | Handling |
|---|---|
| Ambiguous answers | Values are strictly unique (min gap 3), so argmax/argmin/degree ties can't happen; thresholds never equal a data value |
| Money arithmetic | Integer cents with half-up tax, so there is no float drift; audit discrepancies are injected in 50% of audit tasks |
| Graph questions | Shortest-path targets are guaranteed reachable, ≥2 layers apart, and in 70% of cases chosen with competing alternative routes ("hard"); reachability targets Yes/No 50/50 |
| Messy model output | Plain JSON, ```json fences, `<think>` blocks from reasoning models, trailing prose, and a regex fallback |
| Answer formats | `$1,234.50`, `12%`, `Yes/True/1`, case and whitespace differences, all with numeric tolerance |
| API failures | Retries honour the server's `Retry-After`/Gemini `retryDelay` hints on 429/5xx/network errors; a retired Gemini model (404) automatically falls back to the stable `gemini-flash-lite-latest` alias; errors are recorded per task; **fail-fast** after 3 consecutive errors at the start (bad key or model name) |
| Missing keys | A clear message names the env var; `.env` support; keys are masked in the dashboard |
| Text-only models | Sarvam refuses image mode with a clear error; the text control uses the *printed* total, so audit answers aren't leaked |
| Determinism | No Python `hash()` or set-order dependence (found by a cross-process `PYTHONHASHSEED` test); fixed PNG encoding |
| Cost control | `--max-groups` keeps complete counterfactual groups, picked round-robin across domains; `--sleep` handles free tiers; the text control uses 1 call per group |

## 9. Limitations and notes

- Bit-exact hashes assume the same platform and library versions (recorded in `manifest.json → environment`;
  pinned in `requirements-lock.txt` / Docker). Questions and ground truth are identical across Windows and Linux.
- Graph and document domains do not use `deceptive_axis`, because they have no axis to truncate.
- Mock results are simulated. Spend real-provider credits on `--max-groups` subsets first.
- Sarvam's chat API (`sarvam-105b`) is text-only, so it serves as the reasoning control, not as the VLM under test.
- Provider request and response formats are covered by HTTP-mocked tests. Live accuracy depends on the model and API availability.
