# VisForge — Technical Explanation

This document covers the guide's "Technical Explanation" deliverable: design decisions,
core assumptions, reused components, model choices, task-variation strategy and declared tools.
The usage guide is [README.md](README.md). The evidence is [VALIDATION.md](VALIDATION.md).

## 1. Visual problem and practical impact

**Image family:** business visuals that people rely on to make decisions. That means charts in dashboards
and reports, service and architecture diagrams, and scanned invoices or receipts.

**Problem:** can a VLM be trusted to read these visuals when they arrive the way they do in real life?
Real visuals come with truncated axes, watermarks, phone-scan tilt and faded thermal prints.
When the model fails, is the cause **reasoning**, **perception**, or **robustness to degradation**?

**Why it matters:** this affects accounts-payable automation (approving an invoice whose total doesn't add up),
BI copilots (misreading a chart axis) and incident tooling (misreading dependency graphs).
VisForge reports *which layer* fails, so a team knows whether to fix the prompt, upgrade the model,
or add image pre-processing.

## 2. Pipeline design

```mermaid
flowchart TD
    S(["seed"]) --> DS["derive_seed (SHA-256)"] --> SPEC["data spec"]
    SPEC --> GT[["ground truth<br/>computed once, from data"]]
    SPEC --> R1["generator render<br/>clean · deceptive_axis · visual_clutter"]
    R1 --> R2["perturbations.py<br/>low_contrast_noise · rotation_skew"]
    R1 & R2 & GT --> GATE{"validation gate<br/>image integrity · type parse · independent oracle"}
    GATE -- "reject" --> SUB["retry with derived sub-seed"] --> SPEC
    GATE -- "admit" --> OUT[("dataset.jsonl + manifest.json<br/>stats · reproducibility hashes · diversity")]
    OUT --> IMG["evaluator · image modality (VLM)"]
    OUT --> TXT["evaluator · text modality (reasoning control)"]
    IMG & TXT --> GR["grader"]
    GR --> AN["counterfactual flips<br/>+ 3-layer failure attribution"]
    AN --> REP["report.html / Streamlit"]
```

| Decision | Why |
|---|---|
| The answer comes from the **data spec, never from the image** | The ground truth is exact by construction: numpy for charts, networkx for graphs, integer-cent arithmetic for invoices. |
| **Counterfactual groups** (same seed, same answer, different rendering) | Any clean-pass / perturbed-fail pair isolates a perception failure, because nothing else changed. |
| **Independent oracle** in the validator | The validator recomputes every answer from metadata in separate code, such as `nx.single_source_dijkstra` and invoice maths. A bug in a generator cannot silently corrupt the answer key. |
| **Uniqueness and degeneracy guards** | The gate rejects ties for argmax/argmin/degree, thresholds equal to a data value, counts of 0 or all items, and identical operands. Every question has exactly one correct answer. |
| **Deterministic rendering** | All randomness flows from `derive_seed(seed, purpose, variant)` (SHA-256), never from Python `hash()` or set order. PNGs are written by Pillow with no metadata. The guarantee is identical SHA-256 across processes and runs on the same library versions (`requirements-lock.txt`, Dockerfile). |
| **Text-only reasoning control** | The same question is asked from the data serialised as text. For invoice audits this uses the *printed* total, so nothing is leaked. Every error can then be attributed to reasoning, perception or robustness. |
| **Plain-Python orchestration (no LangGraph)** | The pipeline is a deterministic, linear DAG with no LLM-driven branching. An agent framework would add nondeterminism and dependencies without adding capability. Each stage is a pure function from files to files, so it can be resumed and inspected. |
| **Direct REST providers via `requests`** | No vendor SDKs. Each provider has explicit retry handling (`Retry-After` / Gemini `retryDelay`), fail-fast after 3 initial errors, and Gemini 404 → stable-alias fallback. |

**Evaluation call flow (per task):**

```mermaid
sequenceDiagram
    participant E as evaluator
    participant P as Provider (Gemini / OpenAI / Sarvam / ...)
    participant G as grader
    E->>P: prompt (question + strict JSON format) + base64 PNG (image modality) or data-as-text
    alt HTTP 429 / 5xx / network error
        P-->>E: error + Retry-After / retryDelay
        E->>P: retry after the server-suggested delay (capped)
    else HTTP 404 retired Gemini model
        P-->>E: model not available
        E->>P: switch once to gemini-flash-lite-latest
    end
    P-->>E: raw text (may contain think blocks, code fences, prose)
    E->>E: strip think blocks → JSON extract → regex fallback
    E->>G: predicted answer + ground truth + answer_type + tolerance
    G-->>E: is_correct
    Note over E: 3 consecutive errors at start → fail fast (bad key or model)
```

## 3. Task-variation strategy (meaningful, not cosmetic)

Variation operates on **four independent axes**, and the manifest measures diversity:

1. **Domain:** charts, DAGs and invoices exercise different perceptual skills (bar heights and axes; arrows and edge labels; dense small text and arithmetic).
2. **Structure:** 3 chart types, DAGs of 5–9 nodes with varying layer counts, and invoices with varying item counts. Labels are drawn from realistic business vocabularies.
3. **Question semantics:** 12 question kinds across string, number and boolean answers. They include argmax/argmin, cross-series difference, threshold counting, weighted shortest path, degree, reachability, line lookup, two-line sum, max line, and an **audit task with discrepancies injected in 50% of cases**. Difficulty (easy/medium/hard) depends on the sub-type and question kind. For example, a shortest path becomes "hard" when more than one route connects the two nodes.
4. **Rendering (counterfactual):** five perturbations model real failure sources:
   - misleading design (`deceptive_axis`)
   - document noise (`visual_clutter`: watermarks, stamps, decoy lines)
   - capture quality (`low_contrast_noise`: faded print, JPEG q=35)
   - capture geometry (`rotation_skew`: ±4–7° tilt with perspective)

Rewording alone never counts as variation. Within a group only the rendering changes. Across groups the data, structure and question all change.

## 4. Core assumptions

- Questions have one unambiguous answer, which the gate enforces. Numeric answers are graded with `max(tolerance, 1%)` relative tolerance, so harmless formatting differences are accepted. Answers that are wrong in substance are still marked wrong.
- Perturbations keep the answer *visible*: rotation expands the canvas before cropping, and noise keeps the text legible to a human. A flip is therefore a model weakness, not an impossible task.
- Pixel-hash reproducibility assumes the same platform and pinned library versions; Docker provides this. Questions and answer keys were verified identical on Windows and Linux.

## 5. Reused components

| Component | Used for |
|---|---|
| matplotlib (Agg) | chart and graph rendering |
| Pillow | invoice rendering, perturbations, deterministic PNG/JPEG encoding |
| networkx | DAG construction, layered layout, shortest path / degree / reachability oracles |
| numpy | seeded RNG (`Generator`), noise |
| pydantic v2 | `TaskItem` / `EvalResult` schemas |
| requests | Gemini / OpenAI / OpenRouter / Sarvam / OpenAI-compatible REST calls |
| pandas + streamlit | dashboard |
| pytest | test suite; `mutation_test.py` is a small purpose-built mutation harness (no external tool) |

No pretrained models, datasets or system binaries (graphviz, cairo, poppler) are used to *generate* tasks.

## 6. Model choices

| Role | Model | Reason |
|---|---|---|
| VLM under test (image) | Google `gemini-flash-lite-latest` (default; `--model` overrides) | Free-tier access. The 2.5-series IDs return 404 for new keys, so the evaluator falls back to this stable alias automatically. |
| VLM under test (alternatives) | OpenAI `gpt-4o-mini`, any OpenRouter vision model, any OpenAI-compatible endpoint (Ollama / vLLM) | Pluggable through one `Provider` interface. |
| Reasoning control (text) | Sarvam `sarvam-105b` | Text-only LLM. It scored 18/18 from the serialised data, which independently cross-checks the answer key. |
| Offline simulator | `mock` | Deterministic and calibrated (clean ≈92% down to noise ≈65%), so the whole pipeline, tests and dashboard run with no keys. |

## 7. Tools declared

- **Development assistance:** an AI coding assistant (GitHub Copilot in VS Code) was used to help write and refactor code, tests and documentation. All outputs were run, tested and reviewed by the author.
- **Evaluated models:** listed in §6. They are called only at evaluation time, never to create tasks or answers.
- **Runtime:** Python 3.12 (3.10+ supported). Docker is optional (`Dockerfile`).

## 8. Validation summary (details in VALIDATION.md)

- **Validation gate:** every task is checked for image integrity, answer-type parsing and an independent oracle re-derivation. The bundled run admits 100% with 0 rejections, and the rejection paths are unit-tested.
- **Reproducibility:** each domain is re-rendered twice in-run with an identical SHA-256 and ground truth. A cross-process test runs with `PYTHONHASHSEED` set to 1 and to 2.
- **Mutation testing:** `python mutation_test.py` applies 13 deliberate bugs (grader, flip logic, attribution, validation gate, oracle, seeding) and confirms the test suite catches every one. The report is in `samples/validation_logs/mutation_report.json`.
- **Live evidence:** Gemini image evaluation and the Sarvam text control (`samples/live_gemini/`, `samples/demo_run/`).

## 9. Walkthrough demo (video script, about 4 minutes)

1. `python cli.py demo`: show generate → validation gate → reproducibility MATCH → evaluate → report.
2. Open `samples/live_gemini/report.html`: KPIs, the failure attribution table, the heatmap, and the Visual Failure Spotlight (the invoice audit answered correctly from text but "Yes" on every image).
3. `streamlit run app.py`, opened on `samples/live_gemini`: show the Counterfactual Inspector (clean vs. perturbed side by side) and the Validation tab's live hash-match button.
4. `python mutation_test.py`: show the tests catching all 13 deliberate bugs.
5. Close: three-layer attribution tells a team *what to fix*.
