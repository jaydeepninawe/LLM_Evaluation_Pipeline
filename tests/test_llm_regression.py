"""
DeepEval + Pytest CI/CD Regression Test Suite.
Evaluates model outputs across benchmark test cases and asserts quality metrics against baseline thresholds.
"""

import pytest
from src.config import config
from src.dataset_manager import DatasetManager
from src.evaluator import LLMEvaluator
from src.llm_client import GroqLLMClient


@pytest.mark.regression
def test_llm_quality_regression():
    """
    CI/CD Quality Gate Test:
    1. Evaluates LLM responses on benchmark test dataset.
    2. Compares average Faithfulness, Answer Relevancy, and Hallucination against historical baseline.
    3. Asserts that quality drift does NOT exceed configured threshold (default 5.0%).
    """
    manager = DatasetManager()
    evaluator = LLMEvaluator(cfg=config)
    client = GroqLLMClient(cfg=config)

    # 1. Load benchmark test cases (evaluating sample size for test run)
    test_cases = manager.load_test_cases(sample_size=config.dataset_path.exists() and 100 or 10)
    assert len(test_cases) > 0, "Test dataset is empty!"

    # 2. Execute batch evaluation
    eval_output = evaluator.evaluate_batch(test_cases, client)
    summary = eval_output["summary"]

    # 3. Load baseline metrics
    baseline_data = manager.load_baseline()
    baseline_metrics = baseline_data.get("metrics", {})

    # 4. Perform regression comparison
    regression_analysis = evaluator.check_regression(
        current_metrics=summary,
        baseline_metrics=baseline_metrics,
        max_allowed_drift_pct=config.max_drift_threshold_pct
    )

    # Assertions for CI/CD Quality Gate
    assert summary["avg_faithfulness"] >= config.faithfulness_threshold, (
        f"Faithfulness {summary['avg_faithfulness']} fell below threshold {config.faithfulness_threshold}"
    )

    assert summary["avg_answer_relevancy"] >= config.answer_relevancy_threshold, (
        f"Answer Relevancy {summary['avg_answer_relevancy']} fell below threshold {config.answer_relevancy_threshold}"
    )

    assert summary["avg_hallucination"] <= config.hallucination_threshold, (
        f"Hallucination rate {summary['avg_hallucination']} exceeded threshold {config.hallucination_threshold}"
    )

    assert not regression_analysis["is_regression"], (
        f"Quality regression detected! Quality drift is {regression_analysis['quality_drift_pct']}% "
        f"(max allowed: {config.max_drift_threshold_pct}%)"
    )
