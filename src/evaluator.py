"""VLM evaluation: providers (Gemini / OpenAI / OpenRouter REST + offline mock), robust answer
extraction, automated grading and counterfactual failure analysis."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from .factory import load_dataset
from .schema import AnswerType, EvalResult, PerturbationType, TaskItem
from .validators import resolve_image_path

DEFAULT_MODELS = {
    "gemini": "gemini-flash-lite-latest",
    "openai": "gpt-4o-mini",
    "openrouter": "openai/gpt-4o-mini",
    "sarvam": "sarvam-105b",
    "openai_compat": "qwen2.5vl:7b",
    "mock": "mock-vlm-v1",
}
API_KEY_ENV = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "sarvam": "SARVAM_API_KEY",
    "openai_compat": "VISFORGE_API_KEY",
}
MODALITIES = ("image", "text")
# Abort a run early when the first calls all fail (bad key, wrong model name, no network).
FAIL_FAST_AFTER = 3

ANSWER_HINTS = {
    AnswerType.NUMBER: "a single number only (no units, no currency symbols)",
    AnswerType.BOOLEAN: "exactly Yes or No",
    AnswerType.STRING: "the exact label text as it appears in the image",
}

PROMPT_TEMPLATE = (
    "You are given an image. Answer the question using only what is visible in the image.\n"
    "Question: {question}\n"
    "The answer must be {hint}.\n"
    'Respond with ONLY a JSON object, no markdown: {{"answer": "<value>", '
    '"reasoning": "<short 1-sentence explanation>"}}'
)


TEXT_PROMPT_TEMPLATE = (
    "You are given the exact underlying data of a {kind} as text (no image).\n"
    "{data}\n\n"
    "Question: {question}\n"
    "The answer must be {hint}.\n"
    'Respond with ONLY a JSON object, no markdown: {{"answer": "<value>", '
    '"reasoning": "<short 1-sentence explanation>"}}'
)


def build_prompt(task: TaskItem, modality: str = "image") -> str:
    if modality == "text":
        kind = {"chart": "chart", "graph": "directed workflow graph", "document": "printed invoice"}[task.domain.value]
        return TEXT_PROMPT_TEMPLATE.format(kind=kind, data=task_data_as_text(task), question=task.question,
                                           hint=ANSWER_HINTS[task.answer_type].replace("in the image", "in the data"))
    return PROMPT_TEMPLATE.format(question=task.question, hint=ANSWER_HINTS[task.answer_type])


def _money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def task_data_as_text(task: TaskItem) -> str:
    """Serialise exactly what the image shows (not the hidden answer) for the text-only reasoning control.

    For invoices the *printed* grand total is used, so audit tasks stay answerable but not leaked.
    """
    md = task.metadata
    if task.domain.value == "chart":
        lines = [f"Title: {md['title']}", f"X axis: {md['x_label']}", f"Y axis: {md['y_label']}",
                 "Data table (" + ", ".join(md["series"]) + "):"]
        for i, x in enumerate(md["x_labels"]):
            lines.append(f"  {x}: " + ", ".join(f"{s}={vals[i]}" for s, vals in md["series"].items()))
        return "\n".join(lines)
    if task.domain.value == "graph":
        lines = ["Nodes: " + ", ".join(md["nodes"]), "Directed edges (source -> target : weight):"]
        lines += [f"  {u} -> {v} : {w}" for u, v, w in md["edges"]]
        return "\n".join(lines)
    lines = [f"Invoice {md['invoice_id']}  Date {md['date']}  Vendor {md['vendor']}",
             "Items (name | qty | unit price | line total):"]
    lines += [f"  {it['name']} | {it['qty']} | {_money(it['unit_price_cents'])} | {_money(it['line_total_cents'])}"
              for it in md["items"]]
    lines += [f"Subtotal: {_money(md['subtotal_cents'])}", f"Tax ({md['tax_rate_pct']}%): {_money(md['tax_cents'])}",
              f"Grand Total (as printed): {_money(md['printed_grand_total_cents'])}"]
    return "\n".join(lines)


# =========================================================================== extraction + grading
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_ANSWER_RE = re.compile(r'"?answer"?\s*[:=]\s*"?([^"\n,}]+)', re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_answer(raw: str) -> Optional[str]:
    """Extract the "answer" field from a model response (plain JSON, fenced JSON, or loose text)."""
    if raw is None:
        return None
    text = _THINK_RE.sub("", raw).strip()
    if not text:
        return None
    candidates = [m.group(1).strip() for m in _FENCE_RE.finditer(text)] + [text]
    candidates += [m.group(0) for m in reversed(list(_OBJ_RE.finditer(text)))]
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and "answer" in obj and obj["answer"] is not None:
            return str(obj["answer"]).strip()
    m = _ANSWER_RE.search(text)
    if m:
        return m.group(1).strip().strip("'\"")
    return text.splitlines()[0].strip()


def parse_number(value: str) -> Optional[float]:
    s = str(value).strip().replace("$", "").replace(",", "").replace("%", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        m = _NUM_RE.search(s)
        return float(m.group(0)) if m else None


_TRUE = {"yes", "true", "1", "y"}
_FALSE = {"no", "false", "0", "n"}


def normalize_boolean(value: str) -> Optional[bool]:
    s = str(value).strip().strip(".!\"'").lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    first = s.split()[0] if s.split() else ""
    first = first.strip(".,!;:")
    if first in _TRUE:
        return True
    if first in _FALSE:
        return False
    return None


def _norm_str(value: str) -> str:
    return " ".join(str(value).strip().strip(".\"'`").split()).casefold()


def grade(predicted: Optional[str], ground_truth: str, answer_type: AnswerType | str, tolerance: float = 0.01) -> bool:
    if predicted is None:
        return False
    answer_type = AnswerType(answer_type)
    if answer_type == AnswerType.NUMBER:
        p, g = parse_number(predicted), parse_number(ground_truth)
        if p is None or g is None:
            return False
        return abs(p - g) <= max(tolerance, 0.01 * abs(g))
    if answer_type == AnswerType.BOOLEAN:
        p, g = normalize_boolean(predicted), normalize_boolean(ground_truth)
        return p is not None and p == g
    return _norm_str(predicted) == _norm_str(ground_truth)


# =========================================================================== providers
class Provider:
    name = "base"
    supports_images = True

    def __init__(self, model: Optional[str] = None) -> None:
        self.model = model or DEFAULT_MODELS[self.name]

    def answer(self, task: TaskItem, image_bytes: Optional[bytes], prompt: str) -> tuple[str, Optional[float]]:
        """Return (raw_response_text, simulated_latency_ms or None for measured latency).

        ``image_bytes`` is None for the text-only reasoning control."""
        raise NotImplementedError


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 90,
               retries: int = 4) -> dict[str, Any]:
    last = ""
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last = f"network error: {exc.__class__.__name__}"
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 200:
            return resp.json()
        last = f"HTTP {resp.status_code}: {resp.text[:300]}"
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            time.sleep(_retry_delay(resp, attempt))
            continue
        break
    raise RuntimeError(last)


_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def _retry_delay(resp: Any, attempt: int, cap: float = 65.0) -> float:
    """Honour server hints (Retry-After header, Gemini's retryDelay) before falling back to exponential backoff."""
    hint = (getattr(resp, "headers", None) or {}).get("Retry-After")
    m = _RETRY_DELAY_RE.search(getattr(resp, "text", "") or "")
    for value in (hint, m.group(1) if m else None):
        try:
            if value is not None:
                return min(float(value) + 1.0, cap)
        except ValueError:
            pass
    return float(min(2 ** (attempt + 1), 20))


class GeminiProvider(Provider):
    name = "gemini"
    FALLBACK_MODEL = "gemini-flash-lite-latest"  # Google-maintained alias; survives model retirements

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None) -> None:
        super().__init__(model)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set (export it or pass --api-key).")

    def answer(self, task: TaskItem, image_bytes: Optional[bytes], prompt: str) -> tuple[str, Optional[float]]:
        parts: list[dict[str, Any]] = [{"text": prompt}]
        if image_bytes is not None:
            parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image_bytes).decode()}})
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        try:
            data = _post_json(self._url(), headers, payload)
        except RuntimeError as exc:
            if not str(exc).startswith("HTTP 404") or self.model == self.FALLBACK_MODEL:
                raise
            # Retired/unknown model for this key: switch once to the stable alias for the rest of the run.
            self.model = self.FALLBACK_MODEL
            data = _post_json(self._url(), headers, payload)
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"no candidates (promptFeedback={data.get('promptFeedback')})")
        parts_out = cands[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts_out if not p.get("thought")), None

    def _url(self) -> str:
        return f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"


class OpenAICompatibleProvider(Provider):
    name = "openai"
    url = "https://api.openai.com/v1/chat/completions"
    json_mode = True
    key_required = True

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None) -> None:
        super().__init__(model)
        env = API_KEY_ENV[self.name]
        self.api_key = api_key or os.environ.get(env, "")
        if self.key_required and not self.api_key:
            raise ValueError(f"{env} is not set (export it or pass --api-key).")

    def headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def build_payload(self, image_bytes: Optional[bytes], prompt: str) -> dict[str, Any]:
        if image_bytes is None:
            content: Any = prompt
        else:
            b64 = base64.b64encode(image_bytes).decode()
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        payload: dict[str, Any] = {"model": self.model, "temperature": 0,
                                   "messages": [{"role": "user", "content": content}]}
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def answer(self, task: TaskItem, image_bytes: Optional[bytes], prompt: str) -> tuple[str, Optional[float]]:
        data = _post_json(self.url, self.headers(), self.build_payload(image_bytes, prompt))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"no choices in response: {str(data)[:200]}")
        return choices[0].get("message", {}).get("content") or "", None


class OpenRouterProvider(OpenAICompatibleProvider):
    name = "openrouter"
    url = "https://openrouter.ai/api/v1/chat/completions"
    json_mode = False

    def headers(self) -> dict[str, str]:
        h = super().headers()
        h.update({"HTTP-Referer": "https://github.com/visforge", "X-Title": "VisForge"})
        return h


class SarvamProvider(OpenAICompatibleProvider):
    """Sarvam AI chat completions (sarvam-105b). Text-only, so it is used for the reasoning control."""

    name = "sarvam"
    url = "https://api.sarvam.ai/v1/chat/completions"
    json_mode = False
    supports_images = False

    def headers(self) -> dict[str, str]:
        h = super().headers()
        h["api-subscription-key"] = self.api_key
        return h

    def build_payload(self, image_bytes: Optional[bytes], prompt: str) -> dict[str, Any]:
        if image_bytes is not None:
            raise ValueError("sarvam models are text-only; use --modality text")
        payload = super().build_payload(None, prompt)
        payload.update({"reasoning_effort": "low", "max_tokens": 2048})
        return payload


class GenericOpenAICompatProvider(OpenAICompatibleProvider):
    """Any OpenAI-compatible endpoint: local Ollama / vLLM / LM Studio (no key needed), Groq, Together...

    Base URL from ``--base-url`` or VISFORGE_BASE_URL (default: local Ollama)."""

    name = "openai_compat"
    json_mode = False
    key_required = False

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 base_url: Optional[str] = None) -> None:
        super().__init__(model, api_key)
        base = (base_url or os.environ.get("VISFORGE_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        self.url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"


class MockProvider(Provider):
    """Deterministic calibrated simulator of VLM behaviour under perturbations.

    Accuracy targets per perturbation (adjusted by difficulty) mirror typical findings for small
    multimodal models; wrong answers are realistic confusions (neighbouring labels, misread digits,
    off-by-one counts, flipped audits) so the full diagnostic pipeline is exercised offline.
    """

    name = "mock"
    ACCURACY = {
        PerturbationType.CLEAN: 0.92,
        PerturbationType.DECEPTIVE_AXIS: 0.68,
        PerturbationType.VISUAL_CLUTTER: 0.72,
        PerturbationType.LOW_CONTRAST_NOISE: 0.65,
        PerturbationType.ROTATION_SKEW: 0.75,
    }
    DIFFICULTY_SHIFT = {"easy": 0.04, "medium": 0.0, "hard": -0.05}
    TEXT_ACCURACY = 0.97  # reasoning-only control: the data is given exactly, so errors are rare

    def _u(self, *parts: Any) -> float:
        h = hashlib.sha256("|".join(str(p) for p in (self.model, *parts)).encode()).digest()
        return int.from_bytes(h[:8], "big") / 2 ** 64

    def answer(self, task: TaskItem, image_bytes: Optional[bytes], prompt: str) -> tuple[str, Optional[float]]:
        if image_bytes is None:
            p = self.TEXT_ACCURACY
            correct = self._u(task.group_id, "text-correct") < p
        else:
            p = min(0.99, max(0.05, self.ACCURACY[task.perturbation] + self.DIFFICULTY_SHIFT[task.difficulty]))
            correct = self._u(task.task_id, "correct") < p
        answer = task.ground_truth if correct else self._wrong(task)
        reasoning = self._reasoning(task, correct)
        latency = 450 + 900 * self._u(task.task_id, "latency")
        body = json.dumps({"answer": answer, "reasoning": reasoning})
        if self._u(task.task_id, "fence") < 0.15:
            body = f"```json\n{body}\n```"
        return body, round(latency, 1)

    def _candidates(self, task: TaskItem) -> list[str]:
        md = task.metadata
        if "x_labels" in md:
            return list(md["x_labels"])
        if "nodes" in md:
            return list(md["nodes"])
        if "items" in md:
            return [it["name"] for it in md["items"]]
        return []

    def _wrong(self, task: TaskItem) -> str:
        u = self._u(task.task_id, "wrong")
        if task.answer_type == AnswerType.BOOLEAN:
            return "No" if task.ground_truth == "Yes" else "Yes"
        if task.answer_type == AnswerType.STRING:
            others = [c for c in self._candidates(task) if c != task.ground_truth]
            return others[int(u * len(others))] if others else "unknown"
        gt = float(task.ground_truth)
        is_int = gt.is_integer()
        if is_int and abs(gt) <= 12:
            delta = 1 if u < 0.6 else 2
            return str(int(gt + (delta if u * 10 % 2 < 1 else -delta)))
        if task.perturbation == PerturbationType.DECEPTIVE_AXIS:
            factor = 1.35 + 0.8 * u  # reads exaggerated bar heights instead of labels
        else:
            factor = 1 + (0.08 + 0.3 * u) * (1 if u < 0.5 else -1)
        wrong = gt * factor
        if abs(wrong - gt) <= max(task.tolerance, 0.01 * abs(gt)):
            wrong = gt + (10 if is_int else 10.5)
        return str(int(round(wrong))) if is_int else f"{wrong:.2f}"

    @staticmethod
    def _reasoning(task: TaskItem, correct: bool) -> str:
        domain = task.domain.value
        if correct:
            return {"chart": "Read the value labels on the chart and compared them.",
                    "graph": "Traced the arrows and summed the visible edge weights.",
                    "document": "Located the rows in the invoice table and did the arithmetic."}[domain]
        return {
            PerturbationType.CLEAN: "Compared the visible marks directly.",
            PerturbationType.DECEPTIVE_AXIS: "Judged by the relative bar heights, which look very different.",
            PerturbationType.VISUAL_CLUTTER: "The annotations and gridlines suggested this value.",
            PerturbationType.LOW_CONTRAST_NOISE: "The faded digits appeared to read this way.",
            PerturbationType.ROTATION_SKEW: "Aligned the tilted rows and read across.",
        }[task.perturbation]


PROVIDERS: dict[str, type[Provider]] = {
    "mock": MockProvider,
    "gemini": GeminiProvider,
    "openai": OpenAICompatibleProvider,
    "openrouter": OpenRouterProvider,
    "sarvam": SarvamProvider,
    "openai_compat": GenericOpenAICompatProvider,
}


def make_provider(name: str, model: Optional[str] = None, api_key: Optional[str] = None,
                  base_url: Optional[str] = None) -> Provider:
    name = name.lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{name}'. Choose from {sorted(PROVIDERS)}.")
    if name == "mock":
        return MockProvider(model)
    if name == "openai_compat":
        return GenericOpenAICompatProvider(model=model, api_key=api_key, base_url=base_url)
    return PROVIDERS[name](model=model, api_key=api_key)  # type: ignore[call-arg]


# =========================================================================== analysis
def _acc(rs: list[EvalResult]) -> Optional[float]:
    return round(sum(r.is_correct for r in rs) / len(rs), 4) if rs else None


def counterfactual_analysis(results: list[EvalResult]) -> dict[str, Any]:
    """Within each group, a clean PASS paired with a perturbed FAIL isolates a perception failure
    (the reasoning required is identical; only the rendering changed)."""
    groups: dict[str, dict[str, EvalResult]] = defaultdict(dict)
    for r in results:
        groups[r.group_id][r.perturbation.value] = r

    pairs = flips = reverse = 0
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: {"pairs": 0, "flips": 0})
    by_pert: dict[str, dict[str, int]] = defaultdict(lambda: {"pairs": 0, "flips": 0})
    by_cell: dict[str, dict[str, int]] = defaultdict(lambda: {"pairs": 0, "flips": 0})
    events: list[dict[str, Any]] = []
    clean_pass_groups = 0
    for gid, variants in groups.items():
        clean = variants.get(PerturbationType.CLEAN.value)
        if clean is None:
            continue
        clean_pass_groups += int(clean.is_correct)
        for pname, r in variants.items():
            if pname == PerturbationType.CLEAN.value:
                continue
            if not clean.is_correct:
                reverse += int(r.is_correct)
                continue
            pairs += 1
            d = r.domain.value
            cell = f"{d}|{pname}"
            for bucket in (by_domain[d], by_pert[pname], by_cell[cell]):
                bucket["pairs"] += 1
            if not r.is_correct:
                flips += 1
                for bucket in (by_domain[d], by_pert[pname], by_cell[cell]):
                    bucket["flips"] += 1
                events.append({
                    "group_id": gid, "domain": d, "perturbation": pname,
                    "clean_task_id": clean.task_id, "perturbed_task_id": r.task_id,
                    "ground_truth": r.ground_truth,
                    "clean_prediction": clean.predicted_answer,
                    "perturbed_prediction": r.predicted_answer,
                })

    def rate(b: dict[str, int]) -> dict[str, Any]:
        return {**b, "flip_rate": round(b["flips"] / b["pairs"], 4) if b["pairs"] else None}

    return {
        "definition": "flip = clean variant PASS and perturbed variant FAIL within the same group",
        "n_groups": len(groups),
        "clean_pass_groups": clean_pass_groups,
        "pairs_evaluated": pairs,
        "flips": flips,
        "flip_rate": round(flips / pairs, 4) if pairs else None,
        "reverse_flips": reverse,
        "by_domain": {k: rate(v) for k, v in sorted(by_domain.items())},
        "by_perturbation": {k: rate(v) for k, v in sorted(by_pert.items())},
        "by_domain_perturbation": {k: rate(v) for k, v in sorted(by_cell.items())},
        "events": events,
    }



def summarize(results: list[EvalResult], provider: str, model: str) -> dict[str, Any]:
    by = lambda key: {  # noqa: E731
        k: {"n": len(v), "accuracy": _acc(v)}
        for k, v in sorted(_group(results, key).items())
    }
    clean = [r for r in results if r.perturbation == PerturbationType.CLEAN]
    pert = [r for r in results if r.perturbation != PerturbationType.CLEAN]
    matrix: dict[str, dict[str, Optional[float]]] = defaultdict(dict)
    for (d, p), rs in _group(results, lambda r: (r.domain.value, r.perturbation.value)).items():
        matrix[d][p] = _acc(rs)
    clean_acc, pert_acc = _acc(clean), _acc(pert)
    latencies = [r.latency_ms for r in results if r.error is None]
    return {
        "provider": provider,
        "model": model,
        "n_results": len(results),
        "n_errors": sum(1 for r in results if r.error),
        "overall_accuracy": _acc(results),
        "clean_accuracy": clean_acc,
        "perturbed_accuracy": pert_acc,
        "accuracy_drop": round(clean_acc - pert_acc, 4) if clean_acc is not None and pert_acc is not None else None,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "by_domain": by(lambda r: r.domain.value),
        "by_perturbation": by(lambda r: r.perturbation.value),
        "by_difficulty": by(lambda r: r.difficulty),
        "matrix": {d: dict(v) for d, v in matrix.items()},
        "counterfactual": counterfactual_analysis(results),
    }


def _group(results: list[EvalResult], key: Callable[[EvalResult], Any]) -> dict[Any, list[EvalResult]]:
    out: dict[Any, list[EvalResult]] = defaultdict(list)
    for r in results:
        out[key(r)].append(r)
    return out


# =========================================================================== driver
def evaluate_dataset(
    data_dir: Path | str,
    provider: str = "mock",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_groups: Optional[int] = None,
    sleep_s: float = 0.0,
    progress_cb: Optional[Callable[[int, int, EvalResult], None]] = None,
    modality: str = "image",
    base_url: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate a dataset.

    modality="image": every variant is sent as an image (the VLM benchmark).
    modality="text":  reasoning-only control. One clean task per group is sent with its underlying
                      data serialised as text and no image; this tells reasoning errors apart from
                      perception errors. Results go to text_eval_*.json(l).
    """
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}")
    data_dir = Path(data_dir)
    tasks = load_dataset(data_dir)
    if max_groups:
        tasks = _balanced_subset(tasks, max_groups)

    prov = make_provider(provider, model, api_key, base_url)
    if modality == "image" and not prov.supports_images:
        raise ValueError(f"provider '{prov.name}' is text-only; run it with modality='text' (reasoning control)")
    if modality == "text":
        tasks = [t for t in tasks if t.perturbation == PerturbationType.CLEAN]

    results: list[EvalResult] = []
    for i, task in enumerate(tasks):
        image_bytes = resolve_image_path(task, data_dir).read_bytes() if modality == "image" else None
        prompt = build_prompt(task, modality)
        t0 = time.perf_counter()
        error: Optional[str] = None
        try:
            raw, sim_latency = prov.answer(task, image_bytes, prompt)
        except Exception as exc:  # noqa: BLE001 - provider failures are recorded per task
            raw, sim_latency, error = "", None, str(exc)[:300]
        latency = sim_latency if sim_latency is not None else (time.perf_counter() - t0) * 1000
        pred = extract_answer(raw) if raw else None
        res = EvalResult(
            task_id=task.task_id, group_id=task.group_id, domain=task.domain,
            perturbation=task.perturbation, difficulty=task.difficulty,
            provider=prov.name, model=prov.model, raw_response=raw, predicted_answer=pred,
            ground_truth=task.ground_truth,
            is_correct=error is None and grade(pred, task.ground_truth, task.answer_type, task.tolerance),
            latency_ms=round(latency, 1), error=error,
        )
        results.append(res)
        if progress_cb:
            progress_cb(i + 1, len(tasks), res)
        if len(results) == FAIL_FAST_AFTER and all(r.error for r in results):
            raise RuntimeError(f"first {FAIL_FAST_AFTER} calls to '{prov.name}' all failed; aborting. "
                               f"Last error: {results[-1].error}")
        if sleep_s and prov.name != "mock":
            time.sleep(sleep_s)

    summary = summarize(results, prov.name, prov.model)
    summary["modality"] = modality
    prefix = "" if modality == "image" else "text_"
    with open(data_dir / f"{prefix}eval_results.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(r.model_dump_json() + "\n")
    with open(data_dir / f"{prefix}eval_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def _balanced_subset(tasks: list[TaskItem], max_groups: int) -> list[TaskItem]:
    """Keep ``max_groups`` complete counterfactual groups, picked round-robin across domains."""
    by_domain: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        if t.group_id not in by_domain[t.domain.value]:
            by_domain[t.domain.value].append(t.group_id)
    order: list[str] = []
    queues = list(by_domain.values())
    while len(order) < max_groups and any(queues):
        for q in queues:
            if q and len(order) < max_groups:
                order.append(q.pop(0))
    allowed = set(order)
    return [t for t in tasks if t.group_id in allowed]


def failure_attribution(image_results: list[EvalResult], text_results: list[EvalResult]) -> dict[str, Any]:
    """Three-layer diagnosis per counterfactual group:

    reasoning   - the model fails even when given the exact data as text
    perception  - text control passes, but the clean image fails (cannot read the visual)
    robustness  - clean image passes, a perturbed variant fails (counterfactual flip)
    """
    text_by_group = {r.group_id: r for r in text_results if r.error is None}
    img_by_group: dict[str, list[EvalResult]] = _group(image_results, lambda r: r.group_id)
    out: dict[str, Any] = {"groups": 0, "text_accuracy": None, "reasoning_failures": 0,
                           "perception_failures": 0, "robust_groups": 0, "robustness_flips": 0,
                           "by_domain": {}}
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for gid, text_r in text_by_group.items():
        rs = img_by_group.get(gid, [])
        clean = next((r for r in rs if r.perturbation == PerturbationType.CLEAN and r.error is None), None)
        if clean is None:
            continue
        d = by_domain[clean.domain.value]
        out["groups"] += 1
        d["groups"] += 1
        if not text_r.is_correct:
            out["reasoning_failures"] += 1
            d["reasoning_failures"] += 1
        elif not clean.is_correct:
            out["perception_failures"] += 1
            d["perception_failures"] += 1
        else:
            flips = sum(1 for r in rs if r.perturbation != PerturbationType.CLEAN
                        and r.error is None and not r.is_correct)
            out["robust_groups"] += 0 if flips else 1
            out["robustness_flips"] += flips
            d["robustness_flips"] += flips
    if text_by_group:
        out["text_accuracy"] = round(sum(r.is_correct for r in text_by_group.values()) / len(text_by_group), 4)
    out["by_domain"] = {k: dict(v) for k, v in sorted(by_domain.items())}
    return out


def load_attribution(data_dir: Path | str) -> dict[str, Any]:
    text = load_results(data_dir, modality="text")
    image = load_results(data_dir)
    if not text or not image:
        return {}
    return failure_attribution(image, text)


def load_results(data_dir: Path | str, modality: str = "image") -> list[EvalResult]:
    path = Path(data_dir) / ("eval_results.jsonl" if modality == "image" else "text_eval_results.jsonl")
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [EvalResult.model_validate_json(line) for line in fh if line.strip()]


def load_summary(data_dir: Path | str, modality: str = "image") -> dict[str, Any]:
    path = Path(data_dir) / ("eval_summary.json" if modality == "image" else "text_eval_summary.json")
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
