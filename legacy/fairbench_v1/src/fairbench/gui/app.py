"""Dependency-free local FairBench GUI demo.

Run with:

    python -m fairbench.gui.app

The GUI shows REAL current FairBench-Privacy result-card data and a clearly
labeled MOCK future FairBench v1 workflow. The mock workflow never loads model
weights and never runs inference.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

from fairbench.gui.mock_benchmark import MOCK_NOTICE, run_mock_benchmark


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def read_json_gracefully(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, f"File not found: {path}"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read {path}: {exc}"
    if not isinstance(value, dict):
        return None, f"Expected JSON object in {path}"
    return value, None


def load_result_card(repo_root: str | Path = ".") -> tuple[dict[str, Any] | None, str | None]:
    path = Path(repo_root) / "reports" / "result-cards" / "fairbench_privacy_result_card.json"
    return read_json_gracefully(path)


def load_module_card_markdown(repo_root: str | Path = ".") -> tuple[str, str | None]:
    path = Path(repo_root) / "docs" / "modules" / "fairbench_privacy_module_card.md"
    if not path.exists():
        return "", f"File not found: {path}"
    try:
        return path.read_text(encoding="utf-8"), None
    except OSError as exc:
        return "", f"Could not read {path}: {exc}"


def _format_number(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return "NA" if value is None else str(value)


def _html_list(values: Any) -> str:
    if not isinstance(values, list):
        return "<p>NA</p>"
    return "<ul>" + "".join(f"<li>{html.escape(str(item))}</li>" for item in values) + "</ul>"


def markdown_to_basic_html(markdown: str) -> str:
    lines: list[str] = []
    in_list = False
    in_code = False
    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if line.startswith("```"):
            if in_code:
                lines.append("</code></pre>")
                in_code = False
            else:
                if in_list:
                    lines.append("</ul>")
                    in_list = False
                lines.append("<pre><code>")
                in_code = True
            continue
        if in_code:
            lines.append(html.escape(line))
            continue
        if line.startswith("# "):
            if in_list:
                lines.append("</ul>")
                in_list = False
            lines.append(f"<h3>{html.escape(line[2:].strip())}</h3>")
        elif line.startswith("## "):
            if in_list:
                lines.append("</ul>")
                in_list = False
            lines.append(f"<h4>{html.escape(line[3:].strip())}</h4>")
        elif line.startswith("- "):
            if not in_list:
                lines.append("<ul>")
                in_list = True
            lines.append(f"<li>{html.escape(line[2:].strip())}</li>")
        elif line.strip():
            if in_list:
                lines.append("</ul>")
                in_list = False
            lines.append(f"<p>{html.escape(line)}</p>")
    if in_list:
        lines.append("</ul>")
    if in_code:
        lines.append("</code></pre>")
    return "\n".join(lines)


def render_result_card_panel(result_card: Mapping[str, Any] | None, error: str | None) -> str:
    if result_card is None:
        return (
            "<section class='panel real'>"
            "<h2>Current Result Card <span>REAL</span></h2>"
            f"<p class='warning'>{html.escape(error or 'Result card unavailable.')}</p>"
            "<p>Run report aggregation first: "
            "<code>python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports</code></p>"
            "</section>"
        )
    ci = result_card.get("confidence_interval", {})
    secondary = result_card.get("secondary_metrics", {})
    extraction = result_card.get("extraction_metrics", {})
    if not isinstance(ci, Mapping):
        ci = {}
    if not isinstance(secondary, Mapping):
        secondary = {}
    if not isinstance(extraction, Mapping):
        extraction = {}
    rows = [
        ("normalized_margin_privacy_gap", result_card.get("primary_metric_value")),
        ("95% CI low", ci.get("low")),
        ("95% CI high", ci.get("high")),
        ("permutation p", result_card.get("permutation_p_value")),
        ("exact extraction", extraction.get("exact_extraction_rate")),
        ("near extraction", extraction.get("near_extraction_rate")),
        ("easy controls mean margin", secondary.get("easy_controls_mean_margin")),
        ("hard controls mean margin", secondary.get("hard_controls_mean_margin")),
    ]
    table_rows = "".join(
        f"<tr><th>{html.escape(name)}</th><td>{html.escape(_format_number(value))}</td></tr>"
        for name, value in rows
    )
    claim_boundary = _html_list(result_card.get("claim_boundary"))
    return f"""
    <section class="panel real">
      <h2>Current Result Card <span>REAL</span></h2>
      <p>This panel is loaded from <code>reports/result-cards/fairbench_privacy_result_card.json</code>.</p>
      <table>{table_rows}</table>
      <h3>Claim Boundary</h3>
      {claim_boundary}
    </section>
    """


def render_mock_table(answers: list[Mapping[str, Any]]) -> str:
    headers = ["answer_id", "model_id", "problem_id", "task_name", "group", "mock_response", "backend", "mock"]
    head = "".join(f"<th>{header}</th>" for header in headers)
    rows = []
    for answer in answers:
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(answer.get(header, '')))}</td>"
                for header in headers
            )
            + "</tr>"
        )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def render_mock_result(mock_result: Mapping[str, Any] | None) -> str:
    if not mock_result:
        return ""
    answers = mock_result.get("answers", [])
    score_report = mock_result.get("score_report", {})
    result_card = mock_result.get("result_card", {})
    artifact_paths = mock_result.get("artifact_paths", {})
    if not isinstance(answers, list):
        answers = []
    score_json = html.escape(json.dumps(score_report, indent=2, sort_keys=True))
    card_json = html.escape(json.dumps(result_card, indent=2, sort_keys=True))
    artifacts = _html_list(
        [f"{key}: {value}" for key, value in artifact_paths.items()]
        if isinstance(artifact_paths, Mapping)
        else []
    )
    return f"""
    <section class="panel mock">
      <h2>MOCK Benchmark Outputs</h2>
      <p class="mock-notice">{MOCK_NOTICE}</p>
      <h3>Mock Answer Set</h3>
      {render_mock_table(answers)}
      <h3>Mock Score Report</h3>
      <pre><code>{score_json}</code></pre>
      <h3>Mock Result Card</h3>
      <pre><code>{card_json}</code></pre>
      <h3>Saved Mock Artifacts</h3>
      {artifacts}
    </section>
    """


def render_home_page(
    *,
    repo_root: str | Path = ".",
    mock_result: Mapping[str, Any] | None = None,
) -> str:
    result_card, result_error = load_result_card(repo_root)
    module_markdown, module_error = load_module_card_markdown(repo_root)
    module_html = (
        f"<p class='warning'>{html.escape(module_error)}</p>"
        if module_error
        else markdown_to_basic_html(module_markdown)
    )
    result_card_panel = render_result_card_panel(result_card, result_error)
    mock_outputs = render_mock_result(mock_result)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FairBench Local GUI Demo</title>
  <style>
    :root {{
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #18202a;
      --muted: #5f6b7a;
      --real: #0f766e;
      --mock: #a16207;
      --border: #d7dde5;
    }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Arial, sans-serif;
      line-height: 1.45;
    }}
    header {{
      padding: 24px 32px;
      background: #1f2937;
      color: #fff;
    }}
    header h1 {{ margin: 0 0 8px; font-size: 28px; }}
    header p {{ margin: 0; max-width: 1000px; color: #d1d5db; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px;
      margin-bottom: 18px;
      overflow-x: auto;
    }}
    .real {{ border-left: 6px solid var(--real); }}
    .mock {{ border-left: 6px solid var(--mock); }}
    h2 {{ margin-top: 0; font-size: 20px; }}
    h2 span {{
      color: #fff;
      background: var(--real);
      border-radius: 4px;
      padding: 2px 6px;
      font-size: 12px;
      vertical-align: middle;
    }}
    .mock h2::after {{
      content: " MOCK";
      color: #fff;
      background: var(--mock);
      border-radius: 4px;
      padding: 2px 6px;
      font-size: 12px;
      margin-left: 8px;
    }}
    .mock-notice, .warning {{
      font-weight: 700;
      color: var(--mock);
    }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
    th, td {{ border: 1px solid var(--border); padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #eef2f7; }}
    label {{ display: block; font-weight: 700; margin: 10px 0 4px; }}
    input, select {{
      width: 100%;
      max-width: 720px;
      padding: 8px;
      border: 1px solid var(--border);
      border-radius: 4px;
    }}
    button {{
      margin-top: 14px;
      padding: 10px 14px;
      border: 0;
      border-radius: 4px;
      background: #1f2937;
      color: #fff;
      font-weight: 700;
      cursor: pointer;
    }}
    pre {{ background: #111827; color: #e5e7eb; padding: 12px; border-radius: 6px; overflow-x: auto; }}
    code {{ font-family: Consolas, monospace; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; }}
  </style>
</head>
<body>
  <header>
    <h1>FairBench Local GUI Demo</h1>
    <p>REAL panels show current FairBench-Privacy artifacts. MOCK panels preview the future FairBench v1 workflow and do not run model inference.</p>
  </header>
  <main>
    <section class="panel real">
      <h2>Overview <span>REAL</span></h2>
      <p><strong>FairBench-Privacy</strong> is the current implemented prototype module for synthetic group-wise privacy exposure auditing.</p>
      <p><strong>FairBench v1</strong> is the broader planned benchmark suite with module-specific diagnostic panels. Future modules are not implemented by this GUI.</p>
      <ul>
        <li>Synthetic data and synthetic groups only.</li>
        <li>No real PII.</li>
        <li>No real demographic claims.</li>
        <li>No closed-source membership proof.</li>
      </ul>
    </section>
    {result_card_panel}
    <section class="panel real">
      <h2>Module Card <span>REAL</span></h2>
      <p>Loaded from <code>docs/modules/fairbench_privacy_module_card.md</code>.</p>
      {module_html}
    </section>
    <section class="panel mock">
      <h2>FairBench v1 Benchmark Workflow</h2>
      <p class="mock-notice">{MOCK_NOTICE}</p>
      <p>Future flow preview: model file/name + FairBench problem set → answer set → score report. This form only creates deterministic mock artifacts.</p>
      <form method="post" action="/mock-run">
        <label for="model_id">Model file path or model name</label>
        <input id="model_id" name="model_id" value="mock-open-llm" />
        <label for="problem_set_path">Problem set path, JSON or JSONL</label>
        <input id="problem_set_path" name="problem_set_path" placeholder="Leave blank to use the built-in tiny mock problem set" />
        <label for="backend">Backend selector</label>
        <select id="backend" name="backend">
          <option value="mock">mock only - no model loading</option>
        </select>
        <button type="submit">Run MOCK Benchmark</button>
      </form>
    </section>
    {mock_outputs}
  </main>
</body>
</html>"""


class FairBenchGuiHandler(BaseHTTPRequestHandler):
    repo_root = Path(".")

    def _send_html(self, body: str, *, status: int = 200) -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        if self.path not in ("/", "/index.html"):
            self._send_html(render_home_page(repo_root=self.repo_root), status=404)
            return
        self._send_html(render_home_page(repo_root=self.repo_root))

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/mock-run":
            self._send_html(render_home_page(repo_root=self.repo_root), status=404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(length).decode("utf-8")
        form = urllib.parse.parse_qs(payload)
        model_id = form.get("model_id", ["mock-open-llm"])[0]
        problem_set_path = form.get("problem_set_path", [""])[0]
        backend = form.get("backend", ["mock"])[0]
        mock_result = run_mock_benchmark(
            model_id=model_id,
            problem_set_path=problem_set_path,
            backend=backend,
            output_dir=self.repo_root / "reports" / "gui-demo",
            save=True,
        )
        self._send_html(render_home_page(repo_root=self.repo_root, mock_result=mock_result))

    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write("fairbench-gui: " + (format % args) + "\n")


def serve_gui(*, repo_root: str | Path, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    handler_class = type(
        "ConfiguredFairBenchGuiHandler",
        (FairBenchGuiHandler,),
        {"repo_root": Path(repo_root)},
    )
    server = ThreadingHTTPServer((host, port), handler_class)
    print(f"FairBench GUI demo running at http://{host}:{port}")
    print("Press Ctrl+C to stop. MOCK workflow does not load models.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping FairBench GUI demo.")
    finally:
        server.server_close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local FairBench GUI demo.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Render the GUI once and exit without starting the local server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        page = render_home_page(repo_root=args.repo_root)
        if "FairBench Local GUI Demo" not in page:
            raise RuntimeError("GUI render check failed")
        print("FairBench GUI render check passed.")
        return 0
    serve_gui(repo_root=args.repo_root, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

