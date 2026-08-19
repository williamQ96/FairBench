"""CLI for building a validated pre-training study bundle."""

from __future__ import annotations

import argparse
import json

from stratummia.builder import build_study_dataset
from stratummia.bundle import verify_design_bundle, write_design_bundle
from stratummia.schema import load_study_spec
from stratummia.validation import validate_study_dataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a validated StratumMIA study design bundle.")
    parser.add_argument("--spec", required=True, help="Versioned study specification JSON.")
    parser.add_argument("--output-dir", required=True, help="New, empty bundle directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = load_study_spec(args.spec)
    dataset = build_study_dataset(spec)
    validation = validate_study_dataset(dataset)
    validation.require_passed()
    manifest = write_design_bundle(args.output_dir, dataset=dataset, validation=validation)
    verification = verify_design_bundle(args.output_dir)
    result = {"manifest": manifest, "verification": verification}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if verification["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
