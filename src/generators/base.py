"""Abstract generator base class + deterministic I/O helpers."""

from __future__ import annotations

import copy
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .. import perturbations as pt
from ..schema import AnswerType, DomainType, PerturbationType, TaskItem

NATIVE_POST_RENDER = {PerturbationType.LOW_CONTRAST_NOISE, PerturbationType.ROTATION_SKEW}


@dataclass
class GroupSpec:
    """Everything that is shared across counterfactual variants of one seed."""

    sub_type: str
    difficulty: str
    question: str
    ground_truth: str
    answer_type: AnswerType
    metadata: dict[str, Any]
    tolerance: float = 0.01


def derive_seed(*parts: Any) -> int:
    """Stable sub-seed derivation (process-independent, unlike built-in hash())."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_png(img: Image.Image, path: Path) -> str:
    """Save via Pillow (no timestamp/software chunks) so the file hash is reproducible."""
    img.convert("RGB").save(path, format="PNG", optimize=False, compress_level=6)
    return sha256_file(path)


def format_number(value: float) -> str:
    v = float(value)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.2f}"


class BaseTaskGenerator(ABC):
    domain: DomainType
    supported_perturbations: tuple[PerturbationType, ...] = (
        PerturbationType.CLEAN,
        PerturbationType.VISUAL_CLUTTER,
        PerturbationType.LOW_CONTRAST_NOISE,
        PerturbationType.ROTATION_SKEW,
    )

    @abstractmethod
    def build_spec(self, rng: np.random.Generator, seed: int) -> GroupSpec:
        """Create data, question, verified ground truth and metadata for one group."""

    @abstractmethod
    def render(self, spec: GroupSpec, perturbation: PerturbationType, seed: int) -> Image.Image:
        """Render a natively-drawn variant (clean / deceptive_axis / visual_clutter)."""

    def render_variant(self, spec: GroupSpec, perturbation: PerturbationType, seed: int) -> Image.Image:
        if perturbation == PerturbationType.LOW_CONTRAST_NOISE:
            base = self.render(spec, PerturbationType.CLEAN, seed)
            return pt.apply_low_contrast_noise(base, derive_seed(seed, "low_contrast_noise"))
        if perturbation == PerturbationType.ROTATION_SKEW:
            base = self.render(spec, PerturbationType.CLEAN, seed)
            return pt.apply_rotation_skew(base, derive_seed(seed, "rotation_skew"))
        return self.render(spec, perturbation, seed)

    def group_id_for(self, seed: int) -> str:
        return f"{self.domain.value}-{seed}"

    def generate_group(
        self, seed: int, perturbations: Iterable[PerturbationType], output_dir: Path
    ) -> list[TaskItem]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        spec = self.build_spec(rng, seed)
        group_id = self.group_id_for(seed)

        tasks: list[TaskItem] = []
        for p in perturbations:
            p = PerturbationType(p)
            if p not in self.supported_perturbations:
                continue
            img = self.render_variant(spec, p, seed)
            path = output_dir / f"{group_id}__{p.value}.png"
            sha = save_png(img, path)
            tasks.append(
                TaskItem(
                    task_id=f"{group_id}__{p.value}",
                    group_id=group_id,
                    seed=seed,
                    domain=self.domain,
                    sub_type=spec.sub_type,
                    difficulty=spec.difficulty,
                    perturbation=p,
                    question=spec.question,
                    ground_truth=spec.ground_truth,
                    answer_type=spec.answer_type,
                    tolerance=spec.tolerance,
                    image_path=str(path),
                    image_sha256=sha,
                    metadata=copy.deepcopy(spec.metadata),
                )
            )
        return tasks
