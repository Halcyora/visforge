"""VisForge test suite: generators, validation gate, reproducibility, grader, end-to-end pipeline."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_env  # noqa: E402
from src.evaluator import (  # noqa: E402
    counterfactual_analysis, evaluate_dataset, extract_answer, failure_attribution, grade, load_attribution,
)
from src.factory import TaskFactory, load_dataset  # noqa: E402
from src.generators import ChartTaskGenerator, DocumentTaskGenerator, GraphTaskGenerator  # noqa: E402
from src.report import build_report  # noqa: E402
from src.schema import AnswerType, EvalResult, PerturbationType  # noqa: E402
from src.validators import _check_chart, validate_task, verify_reproducibility  # noqa: E402

ALL_PERTS = list(PerturbationType)
GENERATORS = [ChartTaskGenerator, GraphTaskGenerator, DocumentTaskGenerator]


@pytest.mark.parametrize("gen_cls", GENERATORS, ids=lambda c: c.__name__)
def test_generators_produce_valid_counterfactual_groups(gen_cls, tmp_path):
    gen = gen_cls()
    for seed in (3, 11, 2024):
        tasks = gen.generate_group(seed, ALL_PERTS, tmp_path)
        assert {t.perturbation for t in tasks} == set(gen.supported_perturbations)
        assert len({t.group_id for t in tasks}) == 1
        assert len({t.ground_truth for t in tasks}) == 1, "variants must share the same verified answer"
        assert len({t.image_sha256 for t in tasks}) == len(tasks), "variants must differ visually"
        for t in tasks:
            ok, notes = validate_task(t)
            assert ok, notes
            with Image.open(t.image_path) as im:
                assert im.mode == "RGB" and im.width >= 400 and im.height >= 300


@pytest.mark.parametrize("gen_cls", GENERATORS, ids=lambda c: c.__name__)
def test_same_seed_is_pixel_and_answer_reproducible(gen_cls, tmp_path):
    gen = gen_cls()
    assert verify_reproducibility(gen, 77, tmp_path)
    a = gen.generate_group(77, ALL_PERTS, tmp_path / "x")
    b = gen.generate_group(77, ALL_PERTS, tmp_path / "y")
    assert [(t.ground_truth, t.image_sha256) for t in a] == [(t.ground_truth, t.image_sha256) for t in b]


def test_reproducible_across_processes_with_different_hash_seeds(tmp_path):
    """Set/dict-order leaks only show up across interpreter processes (PYTHONHASHSEED)."""
    import os
    import subprocess

    script = (
        "import sys, json; from pathlib import Path; sys.path.insert(0, sys.argv[1]);"
        "from src.generators import get_generator;"
        "out = {d: [t.image_sha256 for t in get_generator(d).generate_group(4242, "
        "get_generator(d).supported_perturbations, Path(sys.argv[2]) / d)] "
        "for d in ('chart', 'graph', 'document')};"
        "print(json.dumps(out))"
    )
    hashes = []
    for hs in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        res = subprocess.run([sys.executable, "-c", script, str(ROOT), str(tmp_path / hs)],
                             capture_output=True, text=True, env=env, check=True)
        hashes.append(json.loads(res.stdout.strip().splitlines()[-1]))
    assert hashes[0] == hashes[1]


def test_validation_gate_rejects_wrong_ground_truth_and_tampered_image(tmp_path):
    task = DocumentTaskGenerator().generate_group(5, [PerturbationType.CLEAN], tmp_path)[0]
    bad_answer = task.model_copy(update={"ground_truth": "Not The Answer" if task.answer_type == AnswerType.STRING
                                         else ("Maybe" if task.answer_type == AnswerType.BOOLEAN else "-1")})
    ok, notes = validate_task(bad_answer)
    assert not ok and any(n.startswith("FAIL") for n in notes)

    Image.new("RGB", (800, 600), "white").save(task.image_path)
    ok, notes = validate_task(task)
    assert not ok
    assert any("near-blank" in n for n in notes) and any("SHA-256" in n for n in notes)


@pytest.mark.parametrize("gen_cls", GENERATORS, ids=lambda c: c.__name__)
def test_validation_gate_rejects_plausible_but_wrong_answer(gen_cls, tmp_path):
    # A well-formed answer of the right type must still be rejected by the independent oracle.
    for seed in (1, 2, 3, 4):
        task = gen_cls().generate_group(seed, [PerturbationType.CLEAN], tmp_path)[0]
        gt = task.ground_truth
        wrong = {AnswerType.NUMBER: lambda: str(float(gt) + 1),
                 AnswerType.BOOLEAN: lambda: "No" if gt == "Yes" else "Yes",
                 AnswerType.STRING: lambda: gt + "X"}[task.answer_type]()
        ok, notes = validate_task(task.model_copy(update={"ground_truth": wrong}))
        assert not ok and any("re-derived answer" in n for n in notes), (seed, notes)


def test_chart_oracle_rejects_tied_extremum():
    md = {"x_labels": ["A", "B", "C"], "series": {"Sales": [10, 30, 30]},
          "question_kind": "argmax", "params": {"series": "Sales"}}
    errors: list[str] = []
    _check_chart(md, errors)
    assert any("argmax is not unique" in e for e in errors)


def _res(gid: str, pert: PerturbationType, ok: bool, domain: str = "chart") -> EvalResult:
    return EvalResult(task_id=f"{gid}-{pert.value}", group_id=gid, domain=domain, perturbation=pert,
                      difficulty="easy", provider="t", model="t", raw_response="", predicted_answer="x",
                      ground_truth="y", is_correct=ok, latency_ms=0.0)


def test_counterfactual_flips_and_three_layer_attribution():
    C, N, R = PerturbationType.CLEAN, PerturbationType.LOW_CONTRAST_NOISE, PerturbationType.ROTATION_SKEW
    image = [
        _res("g1", C, True), _res("g1", N, False), _res("g1", R, True),   # robust: 1 flip
        _res("g2", C, False), _res("g2", N, True), _res("g2", R, False),  # clean fails -> no pairs
        _res("g3", C, True), _res("g3", N, True), _res("g3", R, True),    # fully robust
        _res("g4", C, True), _res("g4", N, False), _res("g4", R, False),  # reasoning fails (text wrong)
    ]
    cf = counterfactual_analysis(image)
    assert (cf["pairs_evaluated"], cf["flips"], cf["reverse_flips"]) == (6, 3, 1)
    assert [e["group_id"] for e in cf["events"]] == ["g1", "g4", "g4"]

    text = [_res(g, C, ok) for g, ok in (("g1", True), ("g2", True), ("g3", True), ("g4", False))]
    att = failure_attribution(image, text)
    assert (att["reasoning_failures"], att["perception_failures"]) == (1, 1)
    assert (att["robustness_flips"], att["robust_groups"]) == (1, 1)
    assert att["text_accuracy"] == 0.75


@pytest.mark.parametrize(
    "pred, gt, atype, tol, expected",
    [
        ("Sample C", "Sample C", "string", 0.01, True),
        ("  sample c. ", "Sample C", "string", 0.01, True),
        ("Sample D", "Sample C", "string", 0.01, False),
        ("$1,234.50", "1234.50", "number", 0.01, True),
        ("1234.5 USD", "1234.50", "number", 0.01, True),
        ("1240", "1234.50", "number", 0.01, True),   # within 1% relative tolerance
        ("1260", "1234.50", "number", 0.01, False),
        ("12%", "12", "number", 0.01, True),
        ("13", "12", "number", 0.0, False),
        ("-15", "-15", "number", 0.0, True),
        ("yes", "Yes", "boolean", 0.01, True),
        ("TRUE", "Yes", "boolean", 0.01, True),
        ("0", "No", "boolean", 0.01, True),
        ("No.", "Yes", "boolean", 0.01, False),
        ("maybe", "No", "boolean", 0.01, False),
        (None, "Yes", "boolean", 0.01, False),
    ],
)
def test_grader_edge_cases(pred, gt, atype, tol, expected):
    assert grade(pred, gt, atype, tol) is expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"answer": "Auth", "reasoning": "most arrows"}', "Auth"),
        ('```json\n{"answer": 42, "reasoning": "sum"}\n```', "42"),
        ('Sure! Here you go: {"answer": "Yes", "reasoning": "x"} hope it helps', "Yes"),
        ('answer: 17.5, because labels', "17.5"),
        ('<think>maybe {"answer": "A"}?</think>{"answer": "B", "reasoning": "final"}', "B"),
    ],
)
def test_extract_answer(raw, expected):
    assert extract_answer(raw) == expected


def test_end_to_end_factory_mock_eval_and_report(tmp_path):
    out = tmp_path / "run"
    manifest = TaskFactory(out, seed=7, tasks_per_domain=2).run()
    assert manifest["reproducibility"]["all_match"] is True
    assert manifest["stats"]["validation_pass_rate"] > 0
    tasks = load_dataset(out)
    assert len(tasks) == manifest["stats"]["tasks_passed"] == 2 * (5 + 4 + 4)
    assert all(t.validation_passed and (out / t.image_path).exists() for t in tasks)

    summary = evaluate_dataset(out, provider="mock")
    assert summary["n_results"] == len(tasks) and summary["n_errors"] == 0
    assert 0.0 <= summary["overall_accuracy"] <= 1.0
    cf = summary["counterfactual"]
    assert cf["pairs_evaluated"] >= cf["flips"] >= 0
    assert (out / "eval_results.jsonl").exists()
    assert json.loads((out / "eval_summary.json").read_text())["provider"] == "mock"

    # Mock provider is deterministic.
    assert evaluate_dataset(out, provider="mock")["overall_accuracy"] == summary["overall_accuracy"]

    html_text = build_report(out).read_text(encoding="utf-8")
    assert "Counterfactual" in html_text and "Accuracy Heatmap" in html_text
    assert "http://" not in html_text and "https://" not in html_text  # fully self-contained


    # Text-only reasoning control + three-way failure attribution appear in the report.
    text_summary = evaluate_dataset(out, provider="mock", modality="text")
    assert text_summary["n_results"] == manifest["diversity"]["groups"]  # one clean task per group
    att = load_attribution(out)
    assert att["groups"] == manifest["diversity"]["groups"]
    assert att["reasoning_failures"] + att["perception_failures"] <= att["groups"]
    assert "Failure Attribution" in build_report(out).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- real-provider wiring
class _FakeResp:
    def __init__(self, status: int, body: dict):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


@pytest.fixture(scope="module")
def one_group(tmp_path_factory):
    out = tmp_path_factory.mktemp("prov")
    TaskFactory(out, seed=3, tasks_per_domain=1, domains=["document"]).run()
    return out


def _capture(monkeypatch, body):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        return _FakeResp(200, body(json))

    monkeypatch.setattr("src.evaluator.requests.post", fake_post)
    return calls


def _gt_for(payload_text: str, out) -> str:
    return next(t.ground_truth for t in load_dataset(out) if t.question in payload_text)


@pytest.mark.parametrize("provider, env", [("openai", "OPENAI_API_KEY"), ("openrouter", "OPENROUTER_API_KEY")])
def test_openai_style_providers_send_image_and_parse(monkeypatch, one_group, provider, env):
    monkeypatch.setenv(env, "k-test")
    calls = _capture(monkeypatch, lambda j: {"choices": [{"message": {"content": json.dumps(
        {"answer": _gt_for(j["messages"][0]["content"][0]["text"], one_group), "reasoning": "r"})}}]})
    s = evaluate_dataset(one_group, provider=provider)
    assert s["n_errors"] == 0 and s["overall_accuracy"] == 1.0
    c = calls[0]
    assert c["headers"]["Authorization"] == "Bearer k-test"
    assert c["json"]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_gemini_provider_payload_and_thought_parts(monkeypatch, one_group):
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    calls = _capture(monkeypatch, lambda j: {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True},
        {"text": json.dumps({"answer": _gt_for(j["contents"][0]["parts"][0]["text"], one_group)})}]}}]})
    s = evaluate_dataset(one_group, provider="gemini")
    assert s["overall_accuracy"] == 1.0
    assert calls[0]["headers"]["x-goog-api-key"] == "g-test"
    assert "gemini-flash-lite-latest:generateContent" in calls[0]["url"]
    assert calls[0]["json"]["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/png"


def test_sarvam_is_text_only_reasoning_control(monkeypatch, one_group):
    monkeypatch.setenv("SARVAM_API_KEY", "sk_test")
    calls = _capture(monkeypatch, lambda j: {"choices": [{"message": {"content": "<think>hmm</think>" + json.dumps(
        {"answer": _gt_for(j["messages"][0]["content"], one_group), "reasoning": "r"})}}]})
    with pytest.raises(ValueError, match="text-only"):
        evaluate_dataset(one_group, provider="sarvam")  # image modality is rejected
    s = evaluate_dataset(one_group, provider="sarvam", modality="text")
    assert s["n_results"] == 1 and s["overall_accuracy"] == 1.0
    c = calls[0]
    assert c["url"] == "https://api.sarvam.ai/v1/chat/completions"
    assert c["headers"]["api-subscription-key"] == "sk_test" and c["json"]["model"] == "sarvam-105b"
    prompt = c["json"]["messages"][0]["content"]
    assert isinstance(prompt, str) and "Grand Total (as printed)" in prompt and "base64" not in prompt


def test_openai_compat_needs_no_key_and_uses_base_url(monkeypatch, one_group):
    monkeypatch.delenv("VISFORGE_API_KEY", raising=False)
    calls = _capture(monkeypatch, lambda j: {"choices": [{"message": {"content": '{"answer": "x"}'}}]})
    evaluate_dataset(one_group, provider="openai_compat", base_url="http://localhost:11434/v1")
    assert calls[0]["url"] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in calls[0]["headers"]


def test_missing_key_and_fail_fast(monkeypatch, one_group):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        evaluate_dataset(one_group, provider="gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "bad")
    monkeypatch.setattr("src.evaluator.requests.post",
                        lambda *a, **k: _FakeResp(401, {"error": {"message": "invalid key"}}))
    with pytest.raises(RuntimeError, match="HTTP 401"):
        evaluate_dataset(one_group, provider="openai")


def test_dotenv_loader_never_overrides_real_env(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text('# c\nSARVAM_API_KEY="sk_file"\nOPENAI_API_KEY=file\nGEMINI_API_KEY=\n', encoding="utf-8")
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "real")
    assert load_env(env) == ["SARVAM_API_KEY"]
    assert os.environ["SARVAM_API_KEY"] == "sk_file" and os.environ["OPENAI_API_KEY"] == "real"


def test_gemini_retired_model_falls_back_to_stable_alias(monkeypatch, one_group):
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    urls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        urls.append(url)
        if "gemini-2.5-flash:" in url:
            return _FakeResp(404, {"error": {"message": "no longer available to new users"}})
        return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": '{"answer": "No"}'}]}}]})

    monkeypatch.setattr("src.evaluator.requests.post", fake_post)
    s = evaluate_dataset(one_group, provider="gemini", model="gemini-2.5-flash")
    assert s["n_errors"] == 0 and s["model"] == "gemini-flash-lite-latest"
    assert sum("gemini-2.5-flash:" in u for u in urls) == 1  # switched once, not per task
