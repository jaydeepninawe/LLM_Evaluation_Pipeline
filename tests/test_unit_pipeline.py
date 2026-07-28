"""
Unit tests for pipeline components (Config, Client, DatasetManager, DatasetValidator, Evaluator, Reporter).
"""

import pytest
from src.config import EvalConfig
from src.dataset_manager import DatasetManager, DatasetValidator
from src.evaluator import LLMEvaluator
from src.reporter import ReportGenerator


@pytest.mark.unit
def test_config_validation(mock_config):
    """Test configuration setup and validation."""
    assert mock_config.use_mock_llm is True
    assert mock_config.faithfulness_threshold == 0.80
    assert mock_config.validate() is True


@pytest.mark.unit
def test_dataset_validator(dataset_manager):
    """Test DatasetValidator schema validation and checks."""
    validator = DatasetValidator()
    
    # Good test cases
    test_cases = dataset_manager.load_test_cases(sample_size=10)
    report = validator.validate_dataset(test_cases)
    assert report.is_valid is True
    assert report.valid_count == 10
    assert len(report.errors) == 0

    # Bad test case missing keys
    bad_cases = [{"id": "bad_01", "input": "test"}]
    bad_report = validator.validate_dataset(bad_cases)
    assert bad_report.is_valid is False
    assert bad_report.invalid_count == 1
    assert len(bad_report.errors) > 0


@pytest.mark.unit
def test_industry_nlp_algorithms(evaluator, sample_test_case):
    """Test ROUGE-L, BLEU-4, and Cosine Relevancy algorithms."""
    candidate = "The primary phases of a Kubernetes Pod lifecycle are Pending, Running, Succeeded, and Failed."
    reference = "The primary phases are Pending, Running, Succeeded, and Failed."
    
    rouge_l = evaluator._calculate_rouge_l(candidate, reference)
    bleu = evaluator._calculate_bleu(candidate, reference)
    cosine_rel = evaluator._calculate_cosine_relevancy(sample_test_case["input"], candidate)

    assert rouge_l > 0.80
    assert bleu >= 0.50
    assert cosine_rel >= 0.80


@pytest.mark.unit
def test_llm_client_generation(llm_client, sample_test_case):
    """Test response generation from LLM client."""
    res = llm_client.generate_response(sample_test_case["input"], sample_test_case["context"])
    assert "output" in res
    assert len(res["output"]) > 0
    assert res["is_mock"] is True
    assert "latency_ms" in res


@pytest.mark.unit
def test_evaluator_metrics(evaluator, sample_test_case):
    """Test single test case metric evaluation."""
    output = "The primary phases are Pending, Running, Succeeded, and Failed."
    metrics = evaluator.evaluate_test_case(
        input_text=sample_test_case["input"],
        actual_output=output,
        context=sample_test_case["context"]
    )
    
    assert "faithfulness" in metrics
    assert "answer_relevancy" in metrics
    assert "hallucination" in metrics
    assert "rouge_l" in metrics
    assert "bleu" in metrics
    assert metrics["faithfulness"] >= 0.80
    assert metrics["passed_all"] is True


@pytest.mark.unit
def test_regression_detection(evaluator):
    """Test quality regression drift detection against baseline."""
    baseline = {
        "faithfulness": 0.90,
        "answer_relevancy": 0.90,
        "hallucination": 0.05,
        "overall_pass_rate": 0.95
    }
    
    good_current = {
        "avg_faithfulness": 0.89,
        "avg_answer_relevancy": 0.91,
        "avg_hallucination": 0.05,
        "overall_pass_rate": 0.94
    }
    reg_good = evaluator.check_regression(good_current, baseline, max_allowed_drift_pct=5.0)
    assert reg_good["is_regression"] is False
    assert reg_good["status"] == "PASSED"


@pytest.mark.unit
def test_reporter_generation(tmp_path, evaluator, sample_test_case):
    """Test generating HTML and Markdown reports."""
    reporter = ReportGenerator(output_dir=tmp_path)
    
    eval_data = {
        "summary": {
            "total_cases": 1,
            "passed_cases": 1,
            "failed_cases": 0,
            "overall_pass_rate": 1.0,
            "avg_faithfulness": 0.95,
            "avg_answer_relevancy": 0.92,
            "avg_hallucination": 0.02,
            "avg_rouge_l": 0.91,
            "avg_bleu": 0.84,
            "p95_latency_ms": 120.0,
            "tokens_per_sec": 125.0
        },
        "results": [{
            "id": sample_test_case["id"],
            "category": "rag_qa",
            "input": sample_test_case["input"],
            "actual_output": "Pending, Running, Succeeded",
            "metrics": {
                "faithfulness": 0.95,
                "answer_relevancy": 0.92,
                "hallucination": 0.02,
                "rouge_l": 0.91,
                "bleu": 0.84,
                "passed_all": True
            }
        }]
    }
    
    regression_data = {
        "is_regression": False,
        "quality_drift_pct": 1.2,
        "max_allowed_drift_pct": 5.0,
        "status": "PASSED",
        "metric_drifts": {"faithfulness_drift_pct": 0.5}
    }

    html_path = reporter.generate_html_report(eval_data, regression_data)
    assert html_path.exists()
    assert html_path.stat().st_size > 0

    md_summary = reporter.generate_markdown_summary(eval_data, regression_data)
    assert "LLM Evaluation & Regression Test Summary" in md_summary
