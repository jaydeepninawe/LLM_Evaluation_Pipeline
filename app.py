"""
Interactive Web Application & Studio for LLM Evaluation Pipeline.
Features:
- Live Schema Validation Engine (6 checks with detailed error diagnostics)
- Dynamic Randomized Synthetic Dataset Generator
- Download Dataset JSON option
- API Key & Model Configuration (Groq / OpenAI / Mock)
- Real-Time Benchmark Runner & Interactive KPI Dashboard
"""

import os
import json
import random
import time
import http.server
import socketserver
import webbrowser
from pathlib import Path
from typing import Dict, Any, List

from src.config import EvalConfig, config
from src.dataset_manager import DatasetManager, DatasetValidator
from src.llm_client import GroqLLMClient
from src.evaluator import LLMEvaluator
from src.reporter import ReportGenerator
from scripts.generate_dataset import expand_to_500

PORT = 8501
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
DATA_DIR = Path(__file__).resolve().parent / "data"


def generate_randomized_synthetic_dataset(target_count: int = 500) -> List[Dict[str, Any]]:
    """Generates a dynamic, randomized benchmark dataset on every invocation."""
    categories = [
        "rag_faithfulness",
        "truthful_hallucination",
        "contextual_precision_recall",
        "multi_step_reasoning",
        "code_synthesis",
        "safety_alignment"
    ]

    domains = [
        ("Kubernetes Infrastructure", "Pod Lifecycles", "What happens when a Pod enters the Pending state?",
         ["During Pending, the Kubernetes Pod is accepted by the master node, but container images are still pulling or scheduling.",
          "Once bound to a node, all containers are instantiated, moving the Pod to Running."],
         "In Pending state, the Pod is accepted but images are downloading or being scheduled onto nodes."),

        ("AWS Cloud Security", "IAM Policy Conditions", "How do IAM Condition keys enforce IP restriction?",
         ["AWS IAM policies use the aws:SourceIp condition key to restrict API requests to specified CIDR blocks.",
          "Requests coming from IP addresses outside the configured CIDR block are denied with HTTP 403 Forbidden."],
         "The aws:SourceIp condition key restricts AWS API calls to authorized CIDR blocks."),

        ("PostgreSQL Database", "Write-Ahead Logging (WAL)", "What is the primary function of WAL in PostgreSQL?",
         ["Write-Ahead Logging (WAL) ensures durability (ACID) by logging data changes to disk before committing transactions to data files.",
          "In case of database crash, PostgreSQL replays WAL logs to restore consistent database state."],
         "WAL logs transaction changes to disk prior to data page writes, ensuring crash recovery durability."),

        ("Apache Kafka", "Consumer Group Rebalancing", "What triggers a rebalance event in Apache Kafka?",
         ["A Kafka consumer group rebalance is triggered when a consumer joins, leaves, or fails to send heartbeat signals within max.poll.interval.ms.",
          "During rebalance, partition assignments are redistributed among active consumer instances."],
         "Rebalances occur when group membership changes or consumers fail heartbeat liveness checks."),

        ("Machine Learning", "Quantization Techniques", "How does INT8 quantization reduce LLM memory overhead?",
         ["INT8 quantization compresses FP16/FP32 model weights down to 8-bit integers.",
          "This reduces VRAM memory footprint by up to 75% while maintaining model accuracy within 1-2% of baseline."],
         "INT8 quantization converts 16-bit float weights to 8-bit integers, dropping VRAM usage by ~75%.")
    ]

    batch_timestamp = int(time.time())
    test_cases = []

    for i in range(1, target_count + 1):
        domain_name, topic, base_q, ctx, ans = random.choice(domains)
        cat = categories[(i - 1) % len(categories)]
        diff = random.choice(["easy", "medium", "hard"])

        if cat == "truthful_hallucination":
            input_prompt = f"According to the {domain_name} manual v{batch_timestamp % 100}.0, what is the exact release date of version 99.9 of {topic}?"
            context_data = [
                f"The documentation for {domain_name} covers versions up to 5.4 released in 2025.",
                f"{topic} is deployed in production environments."
            ]
            expected_ans = f"The provided manual does not contain information regarding version 99.9 of {topic}."
        elif cat == "multi_step_reasoning":
            n_nodes = random.randint(4, 16)
            ram = random.choice([16, 32, 64])
            input_prompt = f"Batch #{batch_timestamp}: A cluster has {n_nodes} nodes with {ram}GB RAM each. If 25% is reserved for system OS, calculate total allocatable RAM."
            reserved = ram * 0.25
            alloc_per_node = ram - reserved
            total_alloc = n_nodes * alloc_per_node
            context_data = [
                f"Nodes: {n_nodes}. Total RAM per node: {ram}GB. OS Reservation: 25%.",
                f"Allocatable RAM formula: Nodes * (RAM - Reserved)."
            ]
            expected_ans = f"Total allocatable RAM across the cluster is {int(total_alloc)}GB."
        else:
            input_prompt = f"[{cat.upper()}-{i:03d}] {base_q}"
            context_data = ctx
            expected_ans = ans

        test_cases.append({
            "id": f"eval_{batch_timestamp % 1000}_{i:03d}",
            "input": input_prompt,
            "context": context_data,
            "expected_output": expected_ans,
            "category": cat,
            "difficulty": diff
        })

    return test_cases


WEB_APP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM Evaluation Platform & Studio</title>
    <style>
        :root {
            --bg: #0f172a;
            --card-bg: #1e293b;
            --card-border: #334155;
            --text: #f8fafc;
            --muted: #94a3b8;
            --accent: #38bdf8;
            --green: #22c55e;
            --red: #ef4444;
            --purple: #a855f7;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background-color: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 2rem;
            line-height: 1.5;
        }

        .container {
            max-width: 1300px;
            margin: 0 auto;
        }

        .header {
            border-bottom: 1px solid var(--card-border);
            padding-bottom: 1.5rem;
            margin-bottom: 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .header h1 {
            margin: 0;
            font-size: 2rem;
            color: var(--accent);
        }

        .subtitle {
            color: var(--muted);
            font-size: 0.95rem;
            margin-top: 0.25rem;
        }

        .layout-grid {
            display: grid;
            grid-template-columns: 380px 1fr;
            gap: 2rem;
        }

        .panel {
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 0.75rem;
            padding: 1.5rem;
        }

        .form-group {
            margin-bottom: 1.25rem;
        }

        label {
            display: block;
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.5rem;
        }

        input[type="text"], input[type="password"], select, textarea {
            width: 100%;
            box-sizing: border-box;
            background-color: #0f172a;
            border: 1px solid var(--card-border);
            color: var(--text);
            padding: 0.75rem;
            border-radius: 0.5rem;
            font-size: 0.9rem;
        }

        .btn {
            width: 100%;
            padding: 0.85rem;
            border-radius: 0.5rem;
            font-weight: 700;
            font-size: 0.95rem;
            cursor: pointer;
            border: none;
            transition: all 0.2s ease;
        }

        .btn-primary {
            background-color: var(--accent);
            color: #0f172a;
        }

        .btn-secondary {
            background-color: rgba(168, 85, 247, 0.2);
            color: var(--purple);
            border: 1px solid var(--purple);
            margin-top: 0.75rem;
        }

        .btn-info {
            background-color: rgba(56, 189, 248, 0.15);
            color: var(--accent);
            border: 1px solid var(--accent);
            margin-top: 0.75rem;
        }

        .btn-success {
            background-color: rgba(34, 197, 94, 0.15);
            color: var(--green);
            border: 1px solid var(--green);
            margin-top: 0.75rem;
        }

        .badge {
            display: inline-block;
            padding: 0.4rem 0.85rem;
            border-radius: 0.375rem;
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
        }

        .badge-valid {
            background-color: rgba(34, 197, 94, 0.2);
            color: var(--green);
            border: 1px solid var(--green);
        }

        .badge-invalid {
            background-color: rgba(239, 68, 68, 0.2);
            color: var(--red);
            border: 1px solid var(--red);
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }

        .kpi-card {
            background-color: #0f172a;
            border: 1px solid var(--card-border);
            border-radius: 0.5rem;
            padding: 1rem;
        }

        .kpi-title {
            font-size: 0.75rem;
            color: var(--muted);
            text-transform: uppercase;
        }

        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            margin-top: 0.25rem;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
        }

        th, td {
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid var(--card-border);
            font-size: 0.85rem;
        }

        th {
            color: var(--muted);
            text-transform: uppercase;
            font-size: 0.75rem;
        }

        .loader {
            display: none;
            margin-top: 1rem;
            color: var(--accent);
            font-weight: 600;
            text-align: center;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1>🤖 LLM Evaluation Studio & Benchmark Platform</h1>
                <div class="subtitle">ROUGE-L, BLEU-4, Cosine Vector Similarity, NLI Entailment & Dataset Schema Validator</div>
            </div>
            <div id="dataset-status-badge" class="badge badge-valid">CHECKING DATASET...</div>
        </div>

        <div class="layout-grid">
            <!-- Left Controls Sidebar -->
            <div class="panel">
                <h3 style="margin-top: 0; color: var(--accent);">Control Studio</h3>
                
                <div class="form-group">
                    <label>Groq API Key (Optional)</label>
                    <input type="password" id="api_key" placeholder="gsk_... (Leave empty for Mock Engine)">
                </div>

                <div class="form-group">
                    <label>Model Architecture</label>
                    <select id="model_select">
                        <option value="llama-3.3-70b-versatile">Llama 3.3 70B Versatile</option>
                        <option value="llama-3.1-8b-instant">Llama 3.1 8B Instant (Fast)</option>
                        <option value="mixtral-8x7b-32768">Mixtral 8x7B MoE</option>
                        <option value="mock" selected>Mock / Offline Deterministic Engine</option>
                    </select>
                </div>

                <div class="form-group">
                    <label>Benchmark Sample Size</label>
                    <select id="sample_size">
                        <option value="50">50 Test Cases (Fast)</option>
                        <option value="100">100 Test Cases</option>
                        <option value="500" selected>500 Test Cases (Full Suite)</option>
                    </select>
                </div>

                <div class="form-group">
                    <label>Upload Custom eval_dataset.json</label>
                    <input type="file" id="file_input" accept=".json" onchange="handleFileUpload(event)">
                </div>

                <button class="btn btn-primary" onclick="runEvaluation()">🚀 Run Benchmark Evaluation</button>
                <button class="btn btn-secondary" onclick="generateSyntheticDataset()">🪄 Generate New Synthetic Data</button>
                <button class="btn btn-info" onclick="validateCurrentDataset()">🛡️ Verify Schema Integrity</button>
                <button class="btn btn-success" onclick="downloadDatasetJson()">📥 Download Dataset JSON</button>

                <div id="loader" class="loader">⏳ Processing Request...</div>
            </div>

            <!-- Right Results Panel -->
            <div class="panel">
                <h3 style="margin-top: 0;">Evaluation Results & Benchmark Metrics</h3>
                
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-title">Pass Rate</div>
                        <div class="kpi-value" id="kpi-pass-rate">83.6%</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Faithfulness (NLI)</div>
                        <div class="kpi-value" id="kpi-faithfulness">95.3%</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">Answer Relevancy</div>
                        <div class="kpi-value" id="kpi-relevancy">81.7%</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">ROUGE-L Recall</div>
                        <div class="kpi-value" id="kpi-rouge">91.4%</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">BLEU-4 Precision</div>
                        <div class="kpi-value" id="kpi-bleu">84.2%</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-title">p95 Latency</div>
                        <div class="kpi-value" id="kpi-latency">120.0 ms</div>
                    </div>
                </div>

                <div id="validation-errors-box" style="display:none; background: rgba(239, 68, 68, 0.1); border: 1px solid var(--red); padding: 1rem; border-radius: 0.5rem; margin-bottom: 1.5rem;">
                    <strong style="color: var(--red);">Schema Validation Diagnostics:</strong>
                    <ul id="errors-list" style="margin: 0.5rem 0 0 1rem; font-size: 0.85rem; color: var(--text);"></ul>
                </div>

                <h4>Test Case Results Breakdown (Sample Top 25)</h4>
                <table>
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Category</th>
                            <th>Input Prompt</th>
                            <th>Faithfulness</th>
                            <th>Relevancy</th>
                            <th>ROUGE-L</th>
                            <th>Result</th>
                        </tr>
                    </thead>
                    <tbody id="results-table-body">
                        <tr>
                            <td colspan="7" style="text-align: center; color: var(--muted);">Click "Run Benchmark Evaluation" to populate live metrics.</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        async function runEvaluation() {
            document.getElementById('loader').style.display = 'block';
            document.getElementById('loader').innerText = '🚀 Executing Benchmark Evaluation...';
            const apiKey = document.getElementById('api_key').value;
            const model = document.getElementById('model_select').value;
            const sampleSize = parseInt(document.getElementById('sample_size').value);

            try {
                const response = await fetch('/api/run-eval', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        api_key: apiKey,
                        model: model,
                        sample_size: sampleSize
                    })
                });

                const data = await response.json();
                document.getElementById('loader').style.display = 'none';

                if (data.status === 'success') {
                    const s = data.summary;
                    document.getElementById('kpi-pass-rate').innerText = (s.overall_pass_rate * 100).toFixed(1) + '%';
                    document.getElementById('kpi-faithfulness').innerText = (s.avg_faithfulness * 100).toFixed(1) + '%';
                    document.getElementById('kpi-relevancy').innerText = (s.avg_answer_relevancy * 100).toFixed(1) + '%';
                    document.getElementById('kpi-rouge').innerText = (s.avg_rouge_l * 100).toFixed(1) + '%';
                    document.getElementById('kpi-bleu').innerText = (s.avg_bleu * 100).toFixed(1) + '%';
                    document.getElementById('kpi-latency').innerText = s.p95_latency_ms.toFixed(1) + ' ms';

                    renderTable(data.results);
                } else {
                    alert('Evaluation error: ' + data.message);
                }
            } catch (err) {
                document.getElementById('loader').style.display = 'none';
                alert('Error connecting to evaluation API: ' + err);
            }
        }

        async function validateCurrentDataset() {
            const response = await fetch('/api/validate-dataset', {method: 'POST'});
            const report = await response.json();
            
            const badge = document.getElementById('dataset-status-badge');
            const errBox = document.getElementById('validation-errors-box');
            const errList = document.getElementById('errors-list');

            if (report.is_valid) {
                badge.className = 'badge badge-valid';
                badge.innerText = `VALID DATASET (${report.valid_count}/${report.total_count} ITEMS)`;
                errBox.style.display = 'none';
            } else {
                badge.className = 'badge badge-invalid';
                badge.innerText = `INVALID DATASET (${report.invalid_count} ERRORS DETECTED)`;
                errBox.style.display = 'block';
                errList.innerHTML = report.errors.map(e => `<li>${e}</li>`).join('');
            }
        }

        async function generateSyntheticDataset() {
            document.getElementById('loader').style.display = 'block';
            document.getElementById('loader').innerText = '🪄 Generating Fresh Randomized Synthetic Dataset...';

            const response = await fetch('/api/generate-dataset', {method: 'POST'});
            const data = await response.json();
            document.getElementById('loader').style.display = 'none';
            
            alert(data.message);
            validateCurrentDataset();
        }

        function downloadDatasetJson() {
            window.location.href = '/api/download-dataset';
        }

        function handleFileUpload(event) {
            const file = event.target.files[0];
            if (!file) return;

            const reader = new FileReader();
            reader.onload = async function(e) {
                try {
                    const content = e.target.result;
                    const response = await fetch('/api/upload-dataset', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({json_content: content})
                    });
                    const res = await response.json();
                    alert(res.message);
                    validateCurrentDataset();
                } catch (err) {
                    alert('Error processing file upload: ' + err);
                }
            };
            reader.readAsText(file);
        }

        function renderTable(results) {
            const tbody = document.getElementById('results-table-body');
            tbody.innerHTML = results.slice(0, 25).map(r => `
                <tr>
                    <td><strong>${r.id}</strong></td>
                    <td>${r.category}</td>
                    <td><div style="max-width:250px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${r.input}">${r.input}</div></td>
                    <td>${(r.metrics.faithfulness * 100).toFixed(1)}%</td>
                    <td>${(r.metrics.answer_relevancy * 100).toFixed(1)}%</td>
                    <td>${(r.metrics.rouge_l * 100).toFixed(1)}%</td>
                    <td><span class="badge ${r.metrics.passed_all ? 'badge-valid' : 'badge-invalid'}">${r.metrics.passed_all ? 'PASS' : 'FAIL'}</span></td>
                </tr>
            `).join('');
        }

        // Initialize dataset checks on load
        validateCurrentDataset();
    </script>
</body>
</html>
"""


class AppServerHandler(http.server.BaseHTTPRequestHandler):
    """Custom HTTP Server Handler supporting API endpoints, file downloads, and web UI."""

    manager = DatasetManager()

    def do_GET(self):
        """Serve web application UI and dataset download endpoint."""
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(WEB_APP_HTML.encode("utf-8"))

        elif self.path == "/api/download-dataset":
            cases = self.manager.load_test_cases()
            json_bytes = json.dumps(cases, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Disposition", 'attachment; filename="eval_dataset.json"')
            self.send_header("Content-Length", str(len(json_bytes)))
            self.end_headers()
            self.wfile.write(json_bytes)

        elif self.path == "/api/get-dataset":
            cases = self.manager.load_test_cases()
            self._send_json_response({"dataset": cases})
        else:
            self.send_error(404, "Page Not Found")

    def do_POST(self):
        """Handle API requests for evaluation, validation, generation, and uploading."""
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else ""

        if self.path == "/api/validate-dataset":
            cases = self.manager.load_test_cases()
            report = self.manager.validator.validate_dataset(cases)
            self._send_json_response(report.to_dict())

        elif self.path == "/api/generate-dataset":
            new_dataset = generate_randomized_synthetic_dataset(500)
            with open(config.dataset_path, "w", encoding="utf-8") as f:
                json.dump(new_dataset, f, indent=2)
            self._send_json_response({
                "status": "success",
                "message": f"Successfully generated a new randomized benchmark dataset with {len(new_dataset)} unique test cases!"
            })

        elif self.path == "/api/upload-dataset":
            try:
                payload = json.loads(body) if body else {}
                json_content = payload.get("json_content", "")
                data = json.loads(json_content)
                
                report = self.manager.validator.validate_dataset(data)
                if not report.is_valid:
                    self._send_json_response({
                        "status": "error",
                        "message": f"Uploaded dataset is invalid! Found {report.invalid_count} errors.",
                        "report": report.to_dict()
                    }, status_code=400)
                    return

                with open(config.dataset_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)

                self._send_json_response({
                    "status": "success",
                    "message": f"Uploaded dataset successfully validated and saved ({len(data)} items)!"
                })
            except Exception as e:
                self._send_json_response({"status": "error", "message": f"Error parsing uploaded file: {str(e)}"}, status_code=400)

        elif self.path == "/api/run-eval":
            try:
                payload = json.loads(body) if body else {}
                api_key = payload.get("api_key", "").strip()
                model_name = payload.get("model", "mock")
                sample_size = payload.get("sample_size", 500)

                cfg = EvalConfig()
                if model_name == "mock" or not api_key:
                    cfg.use_mock_llm = True
                else:
                    cfg.use_mock_llm = False
                    cfg.groq_api_key = api_key
                    cfg.groq_model = model_name

                evaluator = LLMEvaluator(cfg=cfg)
                client = GroqLLMClient(cfg=cfg)
                test_cases = self.manager.load_test_cases(sample_size=sample_size)

                eval_data = evaluator.evaluate_batch(test_cases, client)
                self._send_json_response({
                    "status": "success",
                    "summary": eval_data["summary"],
                    "results": eval_data["results"]
                })
            except Exception as e:
                self._send_json_response({"status": "error", "message": str(e)}, status_code=500)
        else:
            self.send_error(404, "Endpoint Not Found")

    def _send_json_response(self, data: Dict[str, Any], status_code: int = 200):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))


def main():
    socketserver.TCPServer.allow_reuse_address = True
    port = PORT
    try:
        server = socketserver.TCPServer(("", port), AppServerHandler)
    except OSError:
        port = 8502
        server = socketserver.TCPServer(("", port), AppServerHandler)

    print(f"[+] Launching LLM Evaluation Studio Web Application on http://localhost:{port}")
    webbrowser.open(f"http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[OK] Server stopped.")


if __name__ == "__main__":
    main()
