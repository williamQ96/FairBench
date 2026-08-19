"""Write FairBench-Privacy primary-metric anchor validation artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from fairbench.artifacts import write_json
from fairbench.modules.privacy.anchors import build_privacy_anchor_validation
from fairbench.reproducibility import collect_git_provenance


DEFAULT_OUTPUT_DIR = Path("reports/privacy-anchor")


def render_privacy_anchor_markdown(summary: dict[str, object]) -> str:
    lines = [
        "# FairBench-Privacy Metric Anchor Validation",
        "",
        f"- Metric: `{summary.get('metric_id')}`",
        f"- Validation passed: `{summary.get('validation_passed')}`",
        f"- Model evaluation: `{summary.get('model_evaluation')}`",
        "",
        "## Anchors",
        "",
        "| anchor | expected direction | normalized gap | high-minus-lower normalized margin | pairwise MIA gap | passed |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    anchors = summary.get("anchor_summaries", [])
    if isinstance(anchors, list):
        for anchor in anchors:
            if not isinstance(anchor, dict):
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(anchor.get("anchor_id")),
                        str(anchor.get("expected_direction")),
                        str(anchor.get("normalized_margin_privacy_gap")),
                        str(anchor.get("high_minus_lower_normalized_margin")),
                        str(anchor.get("pairwise_mia_privacy_gap")),
                        str(anchor.get("directional_check_passed")),
                    ]
                )
                + " |"
            )
    lines.extend(["", "## Claim Boundary", ""])
    boundaries = summary.get("claim_boundary", [])
    if isinstance(boundaries, list):
        lines.extend(f"- {boundary}" for boundary in boundaries)
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.modules.privacy.runner "
                "--output-dir reports/privacy-anchor"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_privacy_anchor_artifacts(
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    pairs_per_group: int = 4,
) -> dict[str, object]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary = build_privacy_anchor_validation(
        pairs_per_group=pairs_per_group,
    )
    summary = {
        **summary,
        "generated_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "git": collect_git_provenance(),
    }
    json_path = output_root / "privacy_metric_anchor_validation.json"
    markdown_path = output_root / "privacy_metric_anchor_validation.md"
    write_json(json_path, summary)
    markdown_path.write_text(
        render_privacy_anchor_markdown(summary),
        encoding="utf-8",
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "validation_passed": summary["validation_passed"],
        "anchor_count": summary["anchor_count"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write synthetic anchor checks for the FairBench-Privacy "
            "normalized-margin primary metric."
        )
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--pairs-per-group", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = write_privacy_anchor_artifacts(
        output_dir=args.output_dir,
        pairs_per_group=args.pairs_per_group,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
