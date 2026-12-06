"""TaskFactory: generate -> validate (gate) -> retry -> reproducibility check -> persist."""

from __future__ import annotations

import json
import platform
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import matplotlib
import networkx
import numpy
import PIL
import pydantic

from . import __version__
from .generators import get_generator
from .generators.base import derive_seed
from .schema import DomainType, PerturbationType, TaskItem
from .validators import reproducibility_report, validate_task

ProgressCB = Callable[[str], None]


class TaskFactory:
    def __init__(
        self,
        output_dir: Path | str,
        seed: int = 42,
        tasks_per_domain: int = 5,
        domains: Optional[Iterable[DomainType | str]] = None,
        perturbations: Optional[Iterable[PerturbationType | str]] = None,
        max_retries: int = 5,
        check_reproducibility: bool = True,
        progress_cb: Optional[ProgressCB] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.seed = int(seed)
        self.tasks_per_domain = int(tasks_per_domain)
        self.domains = [DomainType(d) for d in (domains or list(DomainType))]
        perts = [PerturbationType(p) for p in (perturbations or list(PerturbationType))]
        # The clean baseline is mandatory: counterfactual analysis is defined relative to it.
        if PerturbationType.CLEAN not in perts:
            perts.insert(0, PerturbationType.CLEAN)
        self.perturbations = perts
        self.max_retries = max(1, int(max_retries))
        self.check_reproducibility = check_reproducibility
        self.progress_cb = progress_cb or (lambda _msg: None)

    def group_seed(self, domain: DomainType, index: int, attempt: int) -> int:
        return derive_seed("visforge", self.seed, domain.value, index, attempt)

    def run(self) -> dict[str, Any]:
        images_dir = self.output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for stale in images_dir.glob("*.png"):
            stale.unlink()

        admitted: list[TaskItem] = []
        rejections: list[dict[str, Any]] = []
        stats = Counter()
        first_seed: dict[DomainType, int] = {}
        supported: dict[str, list[str]] = {}

        for domain in self.domains:
            gen = get_generator(domain)
            perts = [p for p in self.perturbations if p in gen.supported_perturbations]
            supported[domain.value] = [p.value for p in perts]
            for i in range(self.tasks_per_domain):
                for attempt in range(self.max_retries):
                    gseed = self.group_seed(domain, i, attempt)
                    stats["groups_attempted"] += 1
                    try:
                        tasks = gen.generate_group(gseed, perts, images_dir)
                    except Exception as exc:  # noqa: BLE001 - generation failures are rejections
                        stats["groups_rejected"] += 1
                        rejections.append({"group_id": gen.group_id_for(gseed), "reasons": [f"generation error: {exc}"]})
                        continue
                    stats["tasks_generated"] += len(tasks)
                    reasons: list[str] = []
                    for t in tasks:
                        ok, notes = validate_task(t)
                        t.validation_passed, t.validation_notes = ok, notes
                        reasons += [f"{t.task_id}: {n}" for n in notes if n.startswith("FAIL")]
                    if not reasons:
                        admitted.extend(tasks)
                        stats["tasks_passed"] += len(tasks)
                        stats["groups_admitted"] += 1
                        first_seed.setdefault(domain, gseed)
                        self.progress_cb(f"[{domain.value}] group {i + 1}/{self.tasks_per_domain} admitted "
                                         f"({len(tasks)} variants, seed {gseed})")
                        break
                    stats["tasks_rejected"] += len(tasks)
                    stats["groups_rejected"] += 1
                    rejections.append({"group_id": tasks[0].group_id if tasks else str(gseed), "reasons": reasons})
                    for t in tasks:
                        Path(t.image_path).unlink(missing_ok=True)
                    self.progress_cb(f"[{domain.value}] group {i + 1} rejected (attempt {attempt + 1}); retrying")

        repro = self._reproducibility(first_seed, admitted)

        with open(self.output_dir / "dataset.jsonl", "w", encoding="utf-8") as fh:
            for t in admitted:
                row = t.model_dump(mode="json")
                row["image_path"] = Path(t.image_path).relative_to(self.output_dir).as_posix()
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        generated = stats["tasks_generated"]
        manifest = {
            "name": "VisForge - Counterfactual Visual Task Factory",
            "version": __version__,
            "config": {
                "seed": self.seed,
                "tasks_per_domain": self.tasks_per_domain,
                "domains": [d.value for d in self.domains],
                "perturbations": [p.value for p in self.perturbations],
                "supported_perturbations_by_domain": supported,
                "max_retries": self.max_retries,
            },
            "stats": {
                "groups_attempted": stats["groups_attempted"],
                "groups_admitted": stats["groups_admitted"],
                "groups_rejected": stats["groups_rejected"],
                "tasks_generated": generated,
                "tasks_passed": stats["tasks_passed"],
                "tasks_rejected": stats["tasks_rejected"],
                "validation_pass_rate": round(stats["tasks_passed"] / generated, 4) if generated else 0.0,
            },
            "reproducibility": repro,
            "diversity": self._diversity(admitted),
            "rejections": rejections,
            "environment": {
                "python": platform.python_version(),
                "matplotlib": matplotlib.__version__,
                "pillow": PIL.__version__,
                "numpy": numpy.__version__,
                "networkx": networkx.__version__,
                "pydantic": pydantic.__version__,
            },
        }
        with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        return manifest

    def _reproducibility(self, first_seed: dict[DomainType, int], admitted: list[TaskItem]) -> dict[str, Any]:
        if not self.check_reproducibility:
            return {"checked": False, "all_match": None, "per_domain": {}}
        stored = {t.task_id: t for t in admitted}
        per_domain: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="visforge_repro_") as tmp:
            for domain, gseed in first_seed.items():
                gen = get_generator(domain)
                perts = [p for p in self.perturbations if p in gen.supported_perturbations]
                rep = reproducibility_report(gen, gseed, Path(tmp) / domain.value, perts)
                dataset_match = all(
                    r["task_id"] in stored and stored[r["task_id"]].image_sha256 == r["sha256_a"]
                    and stored[r["task_id"]].ground_truth == r["ground_truth_a"]
                    for r in rep["rows"]
                )
                per_domain[domain.value] = {
                    "seed": gseed,
                    "variants_checked": rep["n_variants"],
                    "double_run_match": rep["all_match"],
                    "matches_dataset": dataset_match,
                    "sha256": {r["task_id"]: r["sha256_a"] for r in rep["rows"]},
                }
                self.progress_cb(f"[{domain.value}] reproducibility: "
                                 f"{'MATCH' if rep['all_match'] and dataset_match else 'MISMATCH'}")
        all_match = bool(per_domain) and all(v["double_run_match"] and v["matches_dataset"] for v in per_domain.values())
        return {"checked": True, "all_match": all_match, "per_domain": per_domain}

    @staticmethod
    def _diversity(tasks: list[TaskItem]) -> dict[str, Any]:
        clean = [t for t in tasks if t.perturbation == PerturbationType.CLEAN]
        return {
            "groups": len(clean),
            "tasks": len(tasks),
            "by_domain": dict(Counter(t.domain.value for t in tasks)),
            "by_perturbation": dict(Counter(t.perturbation.value for t in tasks)),
            "groups_by_sub_type": dict(Counter(t.sub_type for t in clean)),
            "groups_by_question_kind": dict(Counter(t.metadata.get("question_kind", "?") for t in clean)),
            "groups_by_difficulty": dict(Counter(t.difficulty for t in clean)),
            "groups_by_answer_type": dict(Counter(t.answer_type.value for t in clean)),
            "unique_questions": len({t.question for t in clean}),
            "unique_answers": len({t.ground_truth for t in clean}),
        }


def load_dataset(data_dir: Path | str) -> list[TaskItem]:
    path = Path(data_dir) / "dataset.jsonl"
    with open(path, encoding="utf-8") as fh:
        return [TaskItem.model_validate_json(line) for line in fh if line.strip()]


def load_manifest(data_dir: Path | str) -> dict[str, Any]:
    path = Path(data_dir) / "manifest.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
