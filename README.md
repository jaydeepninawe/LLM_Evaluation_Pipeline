# Automated LLM Evaluation Pipeline with Regression Testing

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![DeepEval](https://img.shields.io/badge/DeepEval-Framework-purple)
![Groq](https://img.shields.io/badge/Groq-API-orange)
![Pytest](https://img.shields.io/badge/Pytest-Suite-green)
![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-black)

An enterprise-grade continuous evaluation & regression testing framework for Large Language Models (LLMs). Benchmarks model output quality across **Hallucination**, **Faithfulness**, and **Response Relevancy** on **500+ structured test cases**, tracking **p95 latency** and **token throughput** to prevent performance drift in production AI applications.

---

## Key Features & Highlights

- **500+ Benchmark Test Dataset**: Curated evaluation dataset across 6 domains:
  1. `rag_faithfulness`: SQuAD-style context-grounded RAG questions.
  2. `truthful_hallucination`: TruthfulQA-style hallucination traps and ungrounded claim detection.
  3. `contextual_precision_recall`: Evaluating retriever chunk relevance and missing context.
  4. `multi_step_reasoning`: GSM8K-style multi-step numerical & logical reasoning prompts.
  5. `code_synthesis`: Code generation and technical API grounding.
  6. `safety_alignment`: Guardrails and prompt injection resilience.
- **DeepEval AI Safety Metrics**:
  - **Faithfulness** ($\ge 80\%$ target): Measures whether LLM responses are strictly grounded in context without inventing unverified claims.
  - **Answer Relevancy** ($\ge 80\%$ target): Measures how directly the response addresses the prompt.
  - **Hallucination Rate** ($\le 15\%$ target): Detects false or ungrounded claims when evaluating context vs output.
- **Performance & Latency Tracking**:
  - **p95 / p99 Latency (ms)**: Measures tail latency across request batches.
  - **Token Throughput (Tokens/sec)**: Tracks generation speed.
- **CI/CD Quality Regression Guard**: Automated Pytest regression runner integrated with **GitHub Actions** to prevent quality drift ($>5\%$ drop against historical baselines).
- **Interactive Web Dashboard & Server**: Launchable local Web Dashboard (`app.py`) for live metric leaderboards, category breakdowns, and HTML reports.

---

## Architecture Diagram

```mermaid
flowchart TD
    A[Benchmark Dataset: 500+ Test Cases] --> B[Dataset Manager]
    B --> C[Groq LLM Client / Mock Fallback]
    C -->|Generate Output| D[LLM Evaluator Engine]
    
    subgraph Metrics [DeepEval & Performance Engine]
        E[Faithfulness Metric]
        F[Answer Relevancy Metric]
        G[Hallucination Metric]
        H[p95 Latency & Throughput]
    end
    
    D --> Metrics
    Metrics --> I[Regression Analyzer]
    J[Baseline Benchmark Metrics] --> I
    
    I -->|Quality Drift Check| K{Drift > 5%?}
    K -- Yes --> L[CI Quality Gate Failed]
    K -- No --> M[CI Quality Gate Passed]
    
    I --> N[Report Generator]
    N --> O[Interactive HTML Dashboard: app.py]
    N --> P[JSON Artifacts]
```

---

## Repository Structure

```
├── .github/
│   └── workflows/
│       └── llm_eval_ci.yml       # GitHub Actions CI workflow
├── data/
│   ├── eval_dataset.json          # Benchmark dataset (500+ test cases)
│   └── baseline_metrics.json      # Historical metric baselines
├── scripts/
│   └── generate_dataset.py        # Dataset expansion generator script (500 cases)
├── src/
│   ├── config.py                  # Environment config & metric thresholds
│   ├── dataset_manager.py         # Dataset loader, filter, & validator
│   ├── evaluator.py               # DeepEval metric calculator & drift analyzer
│   ├── llm_client.py              # Groq API client & mock fallback generator
│   └── reporter.py               # Interactive HTML & JSON report generator
├── tests/
│   ├── conftest.py                # Pytest fixtures
│   ├── test_unit_pipeline.py      # Unit test suite
│   └── test_llm_regression.py     # CI/CD LLM regression test suite
├── app.py                         # Interactive Web Dashboard & Server
├── main.py                        # CLI entry point
├── requirements.txt               # Dependencies
├── pyproject.toml                 # Pytest & project config
└── README.md                      # Documentation
```

---

## Quick Start

### 1. Clone & Setup Environment

```bash
git clone https://github.com/your-username/llm-eval-pipeline.git
cd llm-eval-pipeline

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file:

```ini
GROQ_API_KEY=your_actual_groq_api_key
USE_MOCK_LLM=false
GROQ_MODEL=llama-3.3-70b-versatile
```

> **Note**: If `GROQ_API_KEY` is omitted or `USE_MOCK_LLM=true`, the system seamlessly runs in **Deterministic Offline Mock Mode**, making local development and CI execution fast, free, and self-contained!

---

## Running Benchmark Evaluations & CLI

### Run Full Benchmark Evaluation (500 Test Cases)

```bash
python main.py run-eval --sample 500
```

Console Output:
```text
=================================================================
                LLM BENCHMARK SUMMARY RESULTS                
=================================================================
Total Test Cases Evaluated : 500
Passed Test Cases          : 418 / 500
Overall Pass Rate          : 83.6%
Average Faithfulness       : 95.3% (Threshold: 80%)
Average Answer Relevancy   : 83.1% (Threshold: 80%)
Average Hallucination Rate : 4.2% (Max Limit: 15%)
-----------------------------------------------------------------
p95 Latency (ms)           : 120.0 ms
Token Throughput (tok/sec) : 644850.0 tok/s
-----------------------------------------------------------------
Regression Analysis Status : PASSED
Calculated Quality Drift   : 0.00% (Limit: 5.0%)
=================================================================

[OK] Interactive HTML Dashboard generated: reports/eval_report.html
[OK] JSON Report Artifact saved: reports/eval_report.json
```

---

## Interactive Web Dashboard (`app.py`)

To launch the local interactive visual dashboard web server on `http://localhost:8501`:

```bash
python app.py
```

---

## Automated Pytest Suite & CI/CD Regression

```bash
# Run unit tests
python -m pytest tests/test_unit_pipeline.py -v

# Run regression test suite
python -m pytest tests/test_llm_regression.py -v
```

---

## License

MIT License. Free for open source and commercial use.
