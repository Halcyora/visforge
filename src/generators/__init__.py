"""Domain generators."""

from ..schema import DomainType
from .base import BaseTaskGenerator, GroupSpec, derive_seed, save_png, sha256_file
from .charts import ChartTaskGenerator
from .documents import DocumentTaskGenerator
from .graphs import GraphTaskGenerator

GENERATORS: dict[DomainType, type[BaseTaskGenerator]] = {
    DomainType.CHART: ChartTaskGenerator,
    DomainType.GRAPH: GraphTaskGenerator,
    DomainType.DOCUMENT: DocumentTaskGenerator,
}


def get_generator(domain: DomainType | str) -> BaseTaskGenerator:
    return GENERATORS[DomainType(domain)]()


__all__ = [
    "BaseTaskGenerator",
    "GroupSpec",
    "ChartTaskGenerator",
    "GraphTaskGenerator",
    "DocumentTaskGenerator",
    "GENERATORS",
    "get_generator",
    "derive_seed",
    "save_png",
    "sha256_file",
]
