"""VisForge command-line interface.

  python cli.py generate --out data/run1 --per-domain 5 --seed 42
  python cli.py evaluate --data data/run1 --provider gemini|openai|openrouter|openai_compat|mock
  python cli.py evaluate --data data/run1 --provider sarvam --modality text   # reasoning control
  python cli.py report   --data data/run1
  python cli.py demo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.config import load_env
from src.evaluator import DEFAULT_MODELS, MODALITIES, evaluate_dataset, load_attribution
from src.factory import TaskFactory
from src.report import build_report
from src.schema import DomainType, PerturbationType


def _generate(out: str, per_domain: int, seed: int, domains: list[str], perts: list[str], max_retries: int) -> dict:
    t0 = time.perf_counter()
    factory = TaskFactory(out, seed=seed, tasks_per_domain=per_domain, domains=domains,
                          perturbations=perts, max_retries=max_retries, progress_cb=print)
    m = factory.run()
    s, r = m["stats"], m["reproducibility"]
    print(f"\n[generate] {s['tasks_passed']} tasks in {m['diversity']['groups']} counterfactual groups "
          f"-> {Path(out) / 'dataset.jsonl'}")
    print(f"[validate] pass rate {s['validation_pass_rate']:.1%} "
          f"(generated {s['tasks_generated']}, rejected {s['tasks_rejected']})")
    print(f"[repro]    hash match: {r['all_match']}  ({time.perf_counter() - t0:.1f}s)")
    return m


def _evaluate(data: str, provider: str, model: str | None, api_key: str | None, max_groups: int | None,
              sleep: float, modality: str = "image", base_url: str | None = None) -> dict:
    def progress(i: int, n: int, res) -> None:
        if provider != "mock" or i == n:
            mark = "PASS" if res.is_correct else ("ERR " if res.error else "FAIL")
            print(f"  [{i}/{n}] {mark} {res.task_id} pred={res.predicted_answer!r} gt={res.ground_truth!r}"
                  + (f" error={res.error}" if res.error else ""))

    s = evaluate_dataset(data, provider=provider, model=model, api_key=api_key, max_groups=max_groups,
                         sleep_s=sleep, progress_cb=progress, modality=modality, base_url=base_url)
    cf = s["counterfactual"]

    def pct(v):
        return "n/a" if v is None else f"{v:.1%}"

    if modality == "text":
        print(f"\n[text-control] provider={s['provider']} model={s['model']} groups={s['n_results']} "
              f"errors={s['n_errors']} reasoning accuracy {pct(s['overall_accuracy'])}")
        _print_attribution(data)
        return s

    print(f"\n[evaluate] provider={s['provider']} model={s['model']} n={s['n_results']} errors={s['n_errors']}")
    print(f"  overall {pct(s['overall_accuracy'])} | clean {pct(s['clean_accuracy'])} | "
          f"perturbed {pct(s['perturbed_accuracy'])} | drop {pct(s['accuracy_drop'])}")
    print(f"  counterfactual flips: {cf['flips']}/{cf['pairs_evaluated']} pairs (flip rate {pct(cf['flip_rate'])})")
    for p, v in cf["by_perturbation"].items():
        print(f"    {p:<20} flip rate {pct(v['flip_rate'])} ({v['flips']}/{v['pairs']})")
    _print_attribution(data)
    return s


def _print_attribution(data: str) -> None:
    a = load_attribution(data)
    if not a:
        return
    print(f"[diagnose] {a['groups']} groups: reasoning failures {a['reasoning_failures']} | "
          f"perception failures {a['perception_failures']} | robustness flips {a['robustness_flips']} | "
          f"fully robust groups {a['robust_groups']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="visforge", description="VisForge - Counterfactual Visual Task Factory")
    sub = parser.add_subparsers(dest="cmd", required=True)
    domains = [d.value for d in DomainType]
    perts = [p.value for p in PerturbationType]

    g = sub.add_parser("generate", help="Generate + validate a counterfactual dataset")
    g.add_argument("--out", default="data/run1")
    g.add_argument("--per-domain", type=int, default=5, help="counterfactual groups per domain")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--domains", nargs="+", choices=domains, default=domains)
    g.add_argument("--perturbations", nargs="+", choices=perts, default=perts)
    g.add_argument("--max-retries", type=int, default=5)

    e = sub.add_parser("evaluate", help="Evaluate a dataset with a VLM provider")
    e.add_argument("--data", default="data/run1")
    e.add_argument("--provider", choices=sorted(DEFAULT_MODELS), default="mock")
    e.add_argument("--model", default=None, help="override default model for the provider")
    e.add_argument("--api-key", default=None,
                   help="defaults to the provider's env var (GEMINI/OPENAI/OPENROUTER/SARVAM_API_KEY), also read from .env")
    e.add_argument("--modality", choices=MODALITIES, default=None,
                   help="image = VLM benchmark (default); text = reasoning-only control (default for sarvam)")
    e.add_argument("--base-url", default=None, help="openai_compat endpoint, e.g. http://localhost:11434/v1")
    e.add_argument("--max-groups", type=int, default=None, help="evaluate only the first N complete groups")
    e.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls (rate limits)")

    r = sub.add_parser("report", help="Build the self-contained HTML report")
    r.add_argument("--data", default="data/run1")

    d = sub.add_parser("demo", help="generate -> validate -> reproducibility -> evaluate (mock) -> report")
    d.add_argument("--out", default="data/demo")
    d.add_argument("--per-domain", type=int, default=6)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--provider", choices=sorted(DEFAULT_MODELS), default="mock")

    args = parser.parse_args(argv)
    load_env()
    try:
        if args.cmd == "generate":
            _generate(args.out, args.per_domain, args.seed, args.domains, args.perturbations, args.max_retries)
        elif args.cmd == "evaluate":
            modality = args.modality or ("text" if args.provider == "sarvam" else "image")
            _evaluate(args.data, args.provider, args.model, args.api_key, args.max_groups, args.sleep,
                      modality, args.base_url)
        elif args.cmd == "report":
            print(f"[report] {build_report(args.data).resolve()}")
        elif args.cmd == "demo":
            m = _generate(args.out, args.per_domain, args.seed, domains, perts, 5)
            if not m["reproducibility"]["all_match"]:
                print("[demo] WARNING: reproducibility check failed")
            _evaluate(args.out, args.provider, None, None, None, 0.0)
            _evaluate(args.out, args.provider, None, None, None, 0.0, modality="text")
            print(f"\n[report] {build_report(args.out).resolve()}")
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
