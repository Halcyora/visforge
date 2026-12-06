# VisForge — Validation Evidence

All evidence below can be reproduced with:

```bash
python -m pytest -q          # 43 passed   (log: samples/validation_logs/pytest_log.txt)
python cli.py demo           # writes data/demo/ (identical copy in samples/demo_run/; log: samples/validation_logs/demo_log.txt)
python mutation_test.py      # 13/13 mutants killed (samples/validation_logs/mutation_report.json)
docker build -t visforge . && docker run --rm visforge   # tests + demo in a clean Linux container
```

## 1. Validation gate statistics (`samples/demo_run/manifest.json → stats`)

| Groups attempted | Groups admitted | Tasks generated | Tasks passed | Tasks rejected | Pass rate |
|---|---|---|---|---|---|
| 18 | 18 | 78 | 78 | 0 | **100%** |

Each task in `dataset.jsonl` has `validation_passed: true` and `validation_notes` that list every check performed.
The gate does reject bad items: `test_validation_gate_rejects_wrong_ground_truth_and_tampered_image`
corrupts a ground truth and edits image pixels, then asserts that both are rejected.

### Checks per task

```mermaid
flowchart LR
    T["task variant"] --> I{"image<br/>exists · RGB · ≥400×300<br/>std > 5 · SHA-256 match"}
    I -- "ok" --> A{"answer<br/>non-empty · parses as answer_type"}
    A -- "ok" --> O{"independent oracle<br/>re-derive from metadata<br/>uniqueness · degeneracy"}
    O -- "ok" --> ADMIT["✅ admit"]
    I -- "fail" --> REJ["❌ reject whole group<br/>→ regenerate with sub-seed"]
    A -- "fail" --> REJ
    O -- "fail" --> REJ
```
| Layer | Check |
|---|---|
| Image | File exists, decodes as RGB, is at least 400×300, pixel std > 5.0 (not blank), and its SHA-256 equals the recorded hash |
| Answer | Non-empty and parses as the declared `answer_type` (number / boolean / string) |
| Chart oracle | Argmax/argmin is strictly unique, all values are distinct, difference is recomputed, the threshold is not equal to any value, and the count is non-degenerate |
| Graph oracle | The graph is a DAG, Dijkstra cost is recomputed and the target is reachable, the in/out-degree max is unique, and reachability is recomputed |
| Invoice oracle | Item names are unique, line totals are unique, subtotal, tax (half-up, integer cents) and grand total are recomputed, and the audit label agrees with the printed vs. true total |

## 2. Reproducibility (`manifest.json → reproducibility`)

For each domain, one counterfactual group is regenerated **twice** in fresh directories. Both runs' answers
and PNG SHA-256 hashes must match each other **and** match the stored dataset.

```mermaid
flowchart LR
    S["seed of one group per domain"] --> R1["generate → dir A"]
    S --> R2["generate → dir B"]
    R1 & R2 --> C{"ground truth + SHA-256<br/>A == B == dataset.jsonl?"}
    C -- "yes" --> M["MATCH → manifest.json"]
    C -- "no" --> F["FAIL → reported, all_match = false"]
```

| Domain | Seed | Variants | Double-run match | Matches dataset |
|---|---|---|---|---|
| chart | 3479508547 | 5 | ✅ | ✅ |
| graph | 1719523527 | 4 | ✅ | ✅ |
| document | 870486657 | 4 | ✅ | ✅ |

Example hashes:
```
chart-3479508547__clean            cdb541088007c2fe613ff731a0da167736016d4a75a20b30c0d1946f3aff8e95
chart-3479508547__deceptive_axis   ec84fab33e90d5f97c75da070032f2b6078e6efb1b9077489872a8d12c6b946c
graph-1719523527__clean            6485232aff4f3dfbbd25521c9131493f6562490c6c44eabbe475c17d586614bd
graph-1719523527__visual_clutter   935d7acc6ec583b1e1e12d3af44f6cedb5c2779b100011cc4d8f684c041e919c
document-870486657__clean          e4d1f4d2d396078ce545b4d9daf4866dc4f2b53974e02ef95f181dd431e2e39f
document-870486657__rotation_skew  6a73861c330348156db662c7bba2d80ac652c6cdf6ebb22ebd12391a40b4b1ad
```

**Cross-process determinism.** `test_reproducible_across_processes_with_different_hash_seeds` generates
every domain in two separate interpreters with `PYTHONHASHSEED=1` and `=2` and asserts identical hashes.
This test caught a real bug during development. `networkx.multipartite_layout(subset_key="layer")`
groups nodes into Python **sets**, so the order of nodes within a layer depended on string hashing.
Graph images matched within one process but not across processes. The fix was to pass explicit ordered layer
lists.

The dashboard's **Validation & Reproducibility** tab reruns this check live in a separate process.

## 3. Test suite (`tests/test_factory.py`, 43 tests)

| Area | Tests |
|---|---|
| Generators | All 3 domains produce valid, gate-passing counterfactual groups with a shared ground truth |
| Reproducibility | Same seed gives identical ground truth and SHA-256 (in-process, per domain), plus the cross-process `PYTHONHASHSEED` test |
| Validation gate | Rejects a corrupted ground truth and a tampered or blank image. Rejects a *plausible, well-formed* wrong answer in every domain (independent oracle). Rejects a tied argmax |
| Counterfactual logic | A hand-built results table checks exact pair, flip and reverse-flip counts and the reasoning / perception / robustness attribution |
| Grader | Strings (case/whitespace), numbers (`$`, commas, `%`, tolerance), booleans (Yes/No/true/false/1/0) |
| JSON extraction | Plain JSON, markdown-fenced JSON, regex fallback |
| Provider wiring (HTTP mocked) | Exact request shape and auth headers for Gemini, OpenAI, OpenRouter, Sarvam and generic OpenAI-compatible endpoints; Gemini thought parts skipped; `<think>` stripping; Sarvam rejects images |
| Failure handling | Missing key gives a clear error; HTTP 401 triggers fail-fast after 3 calls; the `.env` loader never overrides real env vars |
| End-to-end | Factory → mock evaluator → counterfactual analysis → text-only reasoning control → failure attribution → self-contained `report.html` (no external URLs) |

## 4. Independent answer-key cross-check (live Sarvam API)

`python cli.py evaluate --data data/demo --provider sarvam` sent each group's question with its underlying
data as text (no image, no answer) to `sarvam-105b`. **18/18 correct, 0 errors.** A separate model agreed with every
ground truth across all 3 domains and all 11 question kinds present in the set, including the invoice audits with injected discrepancies.
The results are in `samples/demo_run/text_eval_results.jsonl`.

## 5. Evaluation sanity check (mock provider)

| Metric | Value |
|---|---|
| Overall accuracy | 78.2% |
| Clean / perturbed accuracy | 100.0% / 71.7% |
| Counterfactual flips | 17 / 60 clean-pass pairs (28.3%) |

The mock simulator is deterministic and calibrated (target accuracy is about 92% clean and 65–75% perturbed). It shows that grading,
flip detection and reporting work end to end. Real-model numbers come from `--provider gemini|openai|openrouter`.

## 6. Mutation testing (`python mutation_test.py`)

The harness copies the project into a temporary directory and applies **one deliberate bug** per mutant.
It then runs the full test suite. The suite must fail; a failing suite means the mutant is "killed".

```mermaid
flowchart LR
    B["baseline suite<br/>must pass"] --> M["copy project to temp dir<br/>apply ONE deliberate bug"]
    M --> P["pytest -x"]
    P -- "fails" --> K["✅ KILLED<br/>tests caught the bug"]
    P -- "passes" --> S["❌ SURVIVED<br/>test gap → add test"]
    S -. "fix" .-> M
```

| Mutant | Deliberate bug |
|---|---|
| grader-tolerance | numeric grader accepts answers 50% off |
| grader-bool-no | boolean grader no longer understands "No" |
| grader-case | string grader becomes case-sensitive |
| flip-inverted | counterfactual flips counted when the perturbed variant *passes* |
| attribution-perception | perception failures mis-attributed |
| gate-blank-image | validation gate admits blank images |
| gate-hash | validation gate ignores tampered pixels |
| gate-oracle | independent oracle stops re-deriving the answer |
| gate-tie | validation gate admits tied argmax/argmin |
| oracle-audit-swap | invoice audit oracle inverted |
| perturb-unseeded / chart-render-unseeded / doc-render-unseeded | rendering randomness no longer seeded |

**Result: 13/13 killed, mutation score 100%**. Details are in `samples/validation_logs/mutation_report.json`.

**Documented fix.** The first mutation run killed only **9/13**. Four bugs survived:
- flip-inverted
- attribution-perception
- gate-oracle (the existing wrong-answer test was caught by the *type* check instead)
- gate-tie

Five targeted tests were added: `test_validation_gate_rejects_plausible_but_wrong_answer` (×3 domains),
`test_chart_oracle_rejects_tied_extremum` and `test_counterfactual_flips_and_three_layer_attribution`.
After that, all 13 were killed.

## 7. Clean-environment run (Docker) and cross-platform determinism

`docker build -t visforge . && docker run --rm visforge` installs the pinned `requirements-lock.txt` into
`python:3.12-slim`, then runs the test suite and the full demo: **43 passed**, 78/78 tasks admitted,
reproducibility hash match `True`, evaluation with 0 errors.

The same `generate --per-domain 5 --seed 42` was run on Windows and in the Linux container:
- **All 65 task IDs, questions and ground truths are identical** across operating systems.
- **PNG hashes differ.** Font rasterisation in the platform builds of matplotlib/Pillow and FreeType produces different pixels.

Pixel-exact reproducibility therefore holds within an environment, as the per-run and cross-process checks show. The Docker image is the canonical environment for bit-identical images.
