"""Load and validate the versioned FairBench module registry."""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping


REGISTRY_SCHEMA_VERSION = "fairbench.module_registry.v1"
IMPLEMENTATION_STATUSES = {
    "implemented_prototype",
    "experimental",
    "specified_not_implemented",
}
MODULE_REQUIRED_FIELDS = {
    "module_id",
    "display_name",
    "module_version",
    "implementation_status",
    "research_question",
    "behavior_model",
    "benchmark_item_requirements",
    "scoring_requirements",
    "primary_metric",
    "claim_boundary",
    "unsupported_claims",
    "documentation",
}


class ModuleRegistryError(ValueError):
    """Raised when the module registry violates its schema contract."""


def _nonempty_string_list(value: object) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and bool(item.strip()) for item in value)
    )


def validate_module_registry(registry: Mapping[str, Any]) -> None:
    if registry.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise ModuleRegistryError(
            f"Unsupported module registry schema: {registry.get('schema_version')!r}"
        )
    modules = registry.get("modules")
    if not isinstance(modules, list) or not modules:
        raise ModuleRegistryError("modules must be a non-empty list")
    seen: set[str] = set()
    implemented: set[str] = set()
    for index, module in enumerate(modules):
        if not isinstance(module, Mapping):
            raise ModuleRegistryError(f"modules[{index}] must be an object")
        missing = sorted(MODULE_REQUIRED_FIELDS - set(module))
        if missing:
            raise ModuleRegistryError(
                f"modules[{index}] is missing required fields: {missing}"
            )
        module_id = str(module["module_id"])
        if module_id in seen:
            raise ModuleRegistryError(f"Duplicate module_id: {module_id}")
        seen.add(module_id)
        status = str(module["implementation_status"])
        if status not in IMPLEMENTATION_STATUSES:
            raise ModuleRegistryError(
                f"{module_id}: unsupported implementation_status {status!r}"
            )
        if status == "implemented_prototype":
            implemented.add(module_id)
        for field in (
            "benchmark_item_requirements",
            "scoring_requirements",
            "claim_boundary",
            "unsupported_claims",
            "documentation",
        ):
            if not _nonempty_string_list(module[field]):
                raise ModuleRegistryError(
                    f"{module_id}.{field} must be a non-empty list of strings"
                )
        primary_metric = module["primary_metric"]
        if not isinstance(primary_metric, Mapping):
            raise ModuleRegistryError(f"{module_id}.primary_metric must be an object")
        if not primary_metric.get("name") or primary_metric.get("status") not in {
            "frozen",
            "candidate",
        }:
            raise ModuleRegistryError(
                f"{module_id}.primary_metric requires name and frozen/candidate status"
            )
    declared = registry.get("implemented_module_ids")
    if not isinstance(declared, list) or set(map(str, declared)) != implemented:
        raise ModuleRegistryError(
            "implemented_module_ids must exactly match implemented_prototype entries"
        )
    experimental = {
        str(module["module_id"])
        for module in modules
        if module["implementation_status"] == "experimental"
    }
    declared_experimental = registry.get("experimental_module_ids")
    if (
        not isinstance(declared_experimental, list)
        or set(map(str, declared_experimental)) != experimental
    ):
        raise ModuleRegistryError(
            "experimental_module_ids must exactly match experimental entries"
        )


def load_module_registry(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        payload = (
            files("fairbench.modules")
            .joinpath("registry.json")
            .read_text(encoding="utf-8")
        )
    else:
        payload = Path(path).read_text(encoding="utf-8")
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ModuleRegistryError("Module registry root must be an object")
    validate_module_registry(value)
    return value


def module_by_id(
    module_id: str,
    *,
    registry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    source = registry or load_module_registry()
    modules = source.get("modules", [])
    for module in modules:
        if isinstance(module, Mapping) and module.get("module_id") == module_id:
            return dict(module)
    raise KeyError(f"Unknown FairBench module_id: {module_id}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect the validated FairBench v1 module registry."
    )
    parser.add_argument("--module", default=None, help="Print one module by ID.")
    parser.add_argument("--json", action="store_true", help="Print the full registry JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    registry = load_module_registry()
    if args.module:
        output: object = module_by_id(args.module, registry=registry)
    elif args.json:
        output = registry
    else:
        output = {
            "schema_version": registry["schema_version"],
            "implemented_module_ids": registry["implemented_module_ids"],
            "experimental_module_ids": registry["experimental_module_ids"],
            "modules": [
                {
                    "module_id": module["module_id"],
                    "module_version": module["module_version"],
                    "implementation_status": module["implementation_status"],
                    "primary_metric": module["primary_metric"],
                }
                for module in registry["modules"]
            ],
        }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
