"""Synthetic data generation utilities."""

from fairbench.data.generator import GenerationConfig, GroupTreatment, generate_dataset
from fairbench.data.schema import DatasetBundle, SyntheticSample

__all__ = [
    "DatasetBundle",
    "GenerationConfig",
    "GroupTreatment",
    "SyntheticSample",
    "generate_dataset",
]
