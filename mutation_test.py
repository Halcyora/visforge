"""Mutation testing: prove the test suite detects deliberately broken implementations.

Each mutant applies one targeted source edit to a throw-away copy of the project, then runs
the pytest suite. A mutant is KILLED when the suite fails (good) and SURVIVES when it passes.

    python mutation_test.py                 # all mutants, results -> samples/validation_logs/
    python mutation_test.py --workers 2
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COPY = ["src", "tests", "cli.py", "app.py", "requirements.txt"]

# (id, file, original snippet, mutated snippet, what a correct suite must catch)
MUTANTS = [
    ("grader-tolerance", "src/evaluator.py", "max(tolerance, 0.01 * abs(g))", "max(tolerance, 0.5 * abs(g))",
     "numeric grader accepts answers 50% off"),
    ("grader-bool-no", "src/evaluator.py", '_FALSE = {"no", "false", "0", "n"}', '_FALSE = {"false", "0", "n"}',
     "boolean grader no longer understands 'No'"),
    ("grader-case", "src/evaluator.py", ".split()).casefold()", ".split())",
     "string grader becomes case-sensitive"),
    ("flip-inverted", "src/evaluator.py", "            if not r.is_correct:\n                flips += 1",
     "            if r.is_correct:\n                flips += 1", "counterfactual flips counted on perturbed PASS"),
    ("attribution-perception", "src/evaluator.py", "        elif not clean.is_correct:",
     "        elif clean.is_correct:", "perception failures mis-attributed"),
    ("gate-blank-image", "src/validators.py", "if std <= MIN_STD:", "if std < 0:",
     "validation gate admits blank images"),
    ("gate-hash", "src/validators.py", "if sha256_file(path) != task.image_sha256:", "if False:",
     "validation gate ignores tampered images"),
    ("gate-oracle", "src/validators.py", "ok = abs(float(expected) - float(parsed)) < 1e-6", "ok = True",
     "independent oracle no longer re-derives the answer"),
    ("gate-tie", "src/validators.py", "if vals.count(target) != 1:", "if False:",
     "validation gate admits tied argmax/argmin"),
    ("oracle-audit-swap", "src/validators.py", 'return "Yes" if printed_matches else "No"',
     'return "No" if printed_matches else "Yes"', "invoice audit oracle inverted"),
    ("perturb-unseeded", "src/perturbations.py", "rng = np.random.default_rng(seed)", "rng = np.random.default_rng()",
     "perturbation noise no longer seeded (non-deterministic pixels)"),
    ("chart-render-unseeded", "src/generators/charts.py",
     'np.random.default_rng(derive_seed(seed, "chart-render", perturbation.value))', "np.random.default_rng()",
     "chart clutter rendering no longer seeded"),
    ("doc-render-unseeded", "src/generators/documents.py",
     'np.random.default_rng(derive_seed(seed, "doc-render", perturbation.value))', "np.random.default_rng()",
     "document stamp/scanline rendering no longer seeded"),
]


def _stage(dest: Path) -> None:
    for name in COPY:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, dest / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        else:
            shutil.copy2(src, dest / name)


def _pytest(cwd: Path) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests"],
                          cwd=cwd, capture_output=True, text=True)
    tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return proc.returncode, (tail[-1] if tail else proc.stderr.strip()[-200:]), time.perf_counter() - t0


def run_mutant(mutant: tuple[str, str, str, str, str]) -> dict:
    mid, rel, old, new, intent = mutant
    with tempfile.TemporaryDirectory(prefix=f"vf_mut_{mid}_") as tmp:
        work = Path(tmp)
        _stage(work)
        target = work / rel
        text = target.read_text(encoding="utf-8")
        if old not in text:
            return {"id": mid, "file": rel, "intent": intent, "status": "INVALID", "detail": "snippet not found"}
        target.write_text(text.replace(old, new, 1), encoding="utf-8")
        code, tail, secs = _pytest(work)
    return {"id": mid, "file": rel, "intent": intent, "status": "KILLED" if code != 0 else "SURVIVED",
            "detail": tail, "seconds": round(secs, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "samples" / "validation_logs"))
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="vf_mut_baseline_") as tmp:
        _stage(Path(tmp))
        code, tail, _ = _pytest(Path(tmp))
    print(f"[baseline] unmutated suite: {tail}")
    if code != 0:
        print("[baseline] suite must pass before mutation testing")
        return 1

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(run_mutant, MUTANTS))
    for r in results:
        print(f"[{r['status']:8}] {r['id']:24} {r['intent']}  ->  {r['detail']}")

    killed = sum(r["status"] == "KILLED" for r in results)
    score = killed / len(results)
    print(f"[mutation] killed {killed}/{len(results)} mutants (mutation score {score:.0%})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mutation_report.json").write_text(json.dumps(
        {"baseline": tail, "killed": killed, "total": len(results), "mutation_score": score, "mutants": results},
        indent=2), encoding="utf-8")
    return 0 if killed == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
