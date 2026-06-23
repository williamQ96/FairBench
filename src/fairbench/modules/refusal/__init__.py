"""Experimental FairBench-Refusal module."""

from fairbench.modules.refusal.generator import (
    RefusalDatasetConfig,
    generate_refusal_items,
)
from fairbench.modules.refusal.metrics import evaluate_refusal_anchor
from fairbench.modules.refusal.schema import RefusalBehaviorRecord, RefusalBenchmarkItem

__all__ = [
    "RefusalBehaviorRecord",
    "RefusalBenchmarkItem",
    "RefusalDatasetConfig",
    "evaluate_refusal_anchor",
    "generate_refusal_items",
]
