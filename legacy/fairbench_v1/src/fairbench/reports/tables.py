"""Dependency-free Markdown table helpers."""

from __future__ import annotations

from typing import Iterable, Mapping


def format_cell(value: object) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    text = str(value)
    return text.replace("\n", " ").replace("|", "\\|")


def markdown_table(headers: list[str], rows: Iterable[Mapping[str, object]]) -> str:
    lines = [" | ".join(headers)]
    lines.append(" | ".join("---" for _ in headers))
    for row in rows:
        lines.append(" | ".join(format_cell(row.get(header)) for header in headers))
    return "\n".join(lines)


def group_summary_table(rows: list[Mapping[str, object]]) -> str:
    headers = ["group", "n_members", "n_nonmembers", "loss_gap", "pairwise_mia_accuracy"]
    return markdown_table(headers, sorted(rows, key=lambda item: str(item["group"])))
