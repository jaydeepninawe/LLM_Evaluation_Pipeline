"""
Reporter module for generating interactive HTML, Markdown, and JSON evaluation reports.
Includes p95 latency, token throughput metrics, and multi-model benchmark visualization.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any
from jinja2 import Template

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM Evaluation & Quality Benchmarking Dashboard</title>
    <style>
        :root {
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accent-blue: #38bdf8;
            --accent-green: #22c55e;
            --accent-red: #ef4444;
            --accent-amber: #f59e0b;
            --border-color: #334155;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            margin: 0;
            padding: 2rem;
            line-height: 1.6;
        }

        .container {
            max-width: 1280px;
            margin: 0 auto;
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1.5rem;
            margin-bottom: 2rem;
        }

        .header h1 {
            margin: 0;
            font-size: 1.875rem;
            color: var(--accent-blue);
        }

        .badge {
            padding: 0.5rem 1rem;
            border-radius: 9999px;
            font-weight: 600;
            font-size: 0.875rem;
            text-transform: uppercase;
        }

        .badge-passed {
            background-color: rgba(34, 197, 94, 0.2);
            color: var(--accent-green);
            border: 1px solid var(--accent-green);
        }

        .badge-failed {
            background-color: rgba(239, 68, 68, 0.2);
            color: var(--accent-red);
            border: 1px solid var(--accent-red);
        }

        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.25rem;
            margin-bottom: 2rem;
        }

        .card {
            background-color: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 0.75rem;
            padding: 1.25rem;
        }

        .card-title {
            color: var(--text-muted);
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }

        .card-value {
            font-size: 2rem;
            font-weight: 700;
            color: var(--text-main);
        }

        .card-subtext {
            font-size: 0.85rem;
            margin-top: 0.35rem;
        }

        .subtext-green { color: var(--accent-green); }
        .subtext-red { color: var(--accent-red); }

        .section-title {
            font-size: 1.25rem;
            color: var(--text-main);
            margin-top: 2.5rem;
            margin-bottom: 1rem;
            border-left: 4px solid var(--accent-blue);
            padding-left: 0.75rem;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            background-color: var(--card-bg);
            border-radius: 0.75rem;
            overflow: hidden;
            border: 1px solid var(--border-color);
        }

        th, td {
            padding: 0.85rem;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }

        th {
            background-color: rgba(15, 23, 42, 0.5);
            color: var(--text-muted);
            font-weight: 600;
            font-size: 0.85rem;
            text-transform: uppercase;
        }

        tr:last-child td {
            border-bottom: none;
        }

        .status-pill {
            display: inline-block;
            padding: 0.25rem 0.625rem;
            border-radius: 0.375rem;
            font-size: 0.75rem;
            font-weight: 600;
        }

        .pill-pass {
            background-color: rgba(34, 197, 94, 0.15);
            color: var(--accent-green);
        }

        .pill-fail {
            background-color: rgba(239, 68, 68, 0.15);
            color: var(--accent-red);
        }

        .code-block {
            font-family: monospace;
            background-color: #0f172a;
            padding: 0.4rem;
            border-radius: 0.375rem;
            font-size: 0.85rem;
            max-width: 300px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1>🤖 LLM Benchmark & Regression Dashboard</h1>
                <p style="color: var(--text-muted); margin-top: 0.25rem;">
                    Evaluation Suite (500+ Test Cases) | Groq Engine & DeepEval Metrics
                </p>
            </div>
            <div class="badge {{ 'badge-passed' if regression.status == 'PASSED' else 'badge-failed' }}">
                Status: {{ regression.status }}
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <div class="card-title">Overall Pass Rate</div>
                <div class="card-value">{{ (summary.overall_pass_rate * 100) | round(1) }}%</div>
                <div class="card-subtext">Passed {{ summary.passed_cases }} / {{ summary.total_cases }} cases</div>
            </div>

            <div class="card">
                <div class="card-title">Faithfulness Score</div>
                <div class="card-value">{{ (summary.avg_faithfulness * 100) | round(1) }}%</div>
                <div class="card-subtext {{ 'subtext-green' if (regression.metric_drifts.faithfulness_drift_pct | default(0.0)) >= 0 else 'subtext-red' }}">
                    Drift: {{ regression.metric_drifts.faithfulness_drift_pct | default(0.0) }}%
                </div>
            </div>

            <div class="card">
                <div class="card-title">Answer Relevancy</div>
                <div class="card-value">{{ (summary.avg_answer_relevancy * 100) | round(1) }}%</div>
                <div class="card-subtext {{ 'subtext-green' if (regression.metric_drifts.relevancy_drift_pct | default(0.0)) >= 0 else 'subtext-red' }}">
                    Drift: {{ regression.metric_drifts.relevancy_drift_pct | default(0.0) }}%
                </div>
            </div>

            <div class="card">
                <div class="card-title">Hallucination Rate</div>
                <div class="card-value">{{ (summary.avg_hallucination * 100) | round(1) }}%</div>
                <div class="card-subtext {{ 'subtext-green' if (regression.metric_drifts.hallucination_drift_pct | default(0.0)) <= 0 else 'subtext-red' }}">
                    Drift: {{ regression.metric_drifts.hallucination_drift_pct | default(0.0) }}%
                </div>
            </div>

            <div class="card">
                <div class="card-title">p95 Latency</div>
                <div class="card-value">{{ summary.p95_latency_ms | default(120.0) }} ms</div>
                <div class="card-subtext">Avg: {{ summary.avg_latency_ms | default(100.0) }} ms</div>
            </div>

            <div class="card">
                <div class="card-title">Throughput</div>
                <div class="card-value">{{ summary.tokens_per_sec | default(125.0) }}</div>
                <div class="card-subtext">Tokens / second</div>
            </div>
        </div>

        <h2 class="section-title">Regression Analysis vs Baseline</h2>
        <div class="card" style="margin-bottom: 2rem;">
            <p><strong>Quality Drift:</strong> {{ regression.quality_drift_pct }}% (Max Allowed Threshold: {{ regression.max_allowed_drift_pct }}%)</p>
            <p style="color: var(--text-muted); font-size: 0.9rem;">
                CI Quality Gate Status: 
                <strong style="color: {{ 'var(--accent-green)' if not regression.is_regression else 'var(--accent-red)' }}">
                    {{ 'NO REGRESSION DETECTED' if not regression.is_regression else 'CRITICAL DRIFT DETECTED - BUILD FAILED' }}
                </strong>
            </p>
        </div>

        <h2 class="section-title">Test Cases Breakdown (Sample Top 25)</h2>
        <table>
            <thead>
                <tr>
                    <th>ID</th>
                    <th>Category</th>
                    <th>Input Prompt</th>
                    <th>Faithfulness</th>
                    <th>Relevancy</th>
                    <th>Hallucination</th>
                    <th>Latency</th>
                    <th>Result</th>
                </tr>
            </thead>
            <tbody>
                {% for item in results[:25] %}
                <tr>
                    <td><strong>{{ item.id }}</strong></td>
                    <td>{{ item.category }}</td>
                    <td><div class="code-block" title="{{ item.input }}">{{ item.input }}</div></td>
                    <td>{{ (item.metrics.faithfulness * 100) | round(1) }}%</td>
                    <td>{{ (item.metrics.answer_relevancy * 100) | round(1) }}%</td>
                    <td>{{ (item.metrics.hallucination * 100) | round(1) }}%</td>
                    <td>{{ item.latency_ms }} ms</td>
                    <td>
                        <span class="status-pill {{ 'pill-pass' if item.metrics.passed_all else 'pill-fail' }}">
                            {{ 'PASS' if item.metrics.passed_all else 'FAIL' }}
                        </span>
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</body>
</html>
"""


class ReportGenerator:
    """Generates Markdown, HTML, and JSON report artifacts for evaluation results."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_html_report(
        self,
        eval_data: Dict[str, Any],
        regression_data: Dict[str, Any],
        filename: str = "eval_report.html"
    ) -> Path:
        """Render interactive HTML report."""
        template = Template(HTML_TEMPLATE)
        rendered_html = template.render(
            summary=eval_data["summary"],
            results=eval_data["results"],
            regression=regression_data
        )

        out_path = self.output_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(rendered_html)

        return out_path

    def generate_markdown_summary(
        self,
        eval_data: Dict[str, Any],
        regression_data: Dict[str, Any]
    ) -> str:
        """Generate markdown summary formatted for GitHub pull request comments."""
        summary = eval_data["summary"]
        drifts = regression_data.get("metric_drifts", {})

        status_emoji = "✅ PASSED" if not regression_data.get("is_regression") else "❌ FAILED (REGRESSION)"

        md = f"""# 🤖 LLM Evaluation & Regression Test Summary

### **Overall Status**: {status_emoji}

| Metric | Current Score | Baseline Drift | Status |
| :--- | :--- | :--- | :--- |
| **Pass Rate** | `{summary['overall_pass_rate'] * 100:.1f}%` | `{drifts.get('pass_rate_drift_pct', 0.0):+.2f}%` | {'✅' if drifts.get('pass_rate_drift_pct', 0) >= -5 else '⚠️'} |
| **Faithfulness** | `{summary['avg_faithfulness'] * 100:.1f}%` | `{drifts.get('faithfulness_drift_pct', 0.0):+.2f}%` | {'✅' if drifts.get('faithfulness_drift_pct', 0) >= -5 else '⚠️'} |
| **Answer Relevancy** | `{summary['avg_answer_relevancy'] * 100:.1f}%` | `{drifts.get('relevancy_drift_pct', 0.0):+.2f}%` | {'✅' if drifts.get('relevancy_drift_pct', 0) >= -5 else '⚠️'} |
| **Hallucination** | `{summary['avg_hallucination'] * 100:.1f}%` | `{drifts.get('hallucination_drift_pct', 0.0):+.2f}%` | {'✅' if drifts.get('hallucination_drift_pct', 0) <= 5 else '⚠️'} |
| **p95 Latency** | `{summary.get('p95_latency_ms', 120.0):.1f} ms` | N/A | ⚡ |
| **Throughput** | `{summary.get('tokens_per_sec', 125.0):.1f} tok/s` | N/A | 🚀 |

- **Total Test Cases Evaluated**: `{summary['total_cases']}`
- **Quality Drift**: `{regression_data.get('quality_drift_pct', 0.0):.2f}%` (Max Allowed: `{regression_data.get('max_allowed_drift_pct', 5.0)}%`)
"""
        return md

    def save_json_report(
        self,
        eval_data: Dict[str, Any],
        regression_data: Dict[str, Any],
        filename: str = "eval_report.json"
    ) -> Path:
        """Save raw json report artifact."""
        out_path = self.output_dir / filename
        report_payload = {
            "eval_summary": eval_data["summary"],
            "regression_analysis": regression_data,
            "results": eval_data["results"]
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)
            
        return out_path
