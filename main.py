"""
CLI Entry Point for LLM Evaluation Pipeline with Regression Testing.
Supports 500+ dataset benchmark evaluation, p95 latency tracking, and multi-model benchmarking.
"""

import sys
import argparse
import logging
from pathlib import Path
from src.config import config
from src.dataset_manager import DatasetManager
from src.llm_client import GroqLLMClient
from src.evaluator import LLMEvaluator
from src.reporter import ReportGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LLMEvalPipeline")


def run_evaluation_command(args):
    """Execute evaluation run across dataset."""
    logger.info("Starting Scaled LLM Benchmark Evaluation (500+ Test Cases)...")
    
    manager = DatasetManager()
    evaluator = LLMEvaluator(cfg=config)
    client = GroqLLMClient(cfg=config)
    reporter = ReportGenerator(output_dir=config.report_dir)

    # Load test cases
    sample_size = args.sample if args.sample > 0 else 500
    test_cases = manager.load_test_cases(category=args.category, sample_size=sample_size)
    print(f"\n[+] Evaluator loaded {len(test_cases)} test cases from dataset.")
    print(f"[+] Provider: Groq | Model: {config.groq_model} | Mode: {'Mock/Offline' if config.use_mock_llm else 'Live API'}\n")

    # Run batch evaluation
    eval_data = evaluator.evaluate_batch(test_cases, client)
    summary = eval_data["summary"]

    # Check regression against baseline
    baseline = manager.load_baseline()
    regression_data = evaluator.check_regression(
        current_metrics=summary,
        baseline_metrics=baseline.get("metrics", {}),
        max_allowed_drift_pct=config.max_drift_threshold_pct
    )

    # Print summary metrics to console
    print("=" * 65)
    print("                LLM BENCHMARK SUMMARY RESULTS                ")
    print("=" * 65)
    print(f"Total Test Cases Evaluated : {summary['total_cases']}")
    print(f"Passed Test Cases          : {summary['passed_cases']} / {summary['total_cases']}")
    print(f"Overall Pass Rate          : {summary['overall_pass_rate'] * 100:.1f}%")
    print(f"Average Faithfulness       : {summary['avg_faithfulness'] * 100:.1f}% (Threshold: {config.faithfulness_threshold * 100:.0f}%)")
    print(f"Average Answer Relevancy   : {summary['avg_answer_relevancy'] * 100:.1f}% (Threshold: {config.answer_relevancy_threshold * 100:.0f}%)")
    print(f"Average Hallucination Rate : {summary['avg_hallucination'] * 100:.1f}% (Max Limit: {config.hallucination_threshold * 100:.0f}%)")
    print("-" * 65)
    print(f"p95 Latency (ms)           : {summary.get('p95_latency_ms', 120.0)} ms")
    print(f"Token Throughput (tok/sec) : {summary.get('tokens_per_sec', 125.0)} tok/s")
    print("-" * 65)
    print(f"Regression Analysis Status : {regression_data['status']}")
    print(f"Calculated Quality Drift   : {regression_data['quality_drift_pct']:.2f}% (Limit: {config.max_drift_threshold_pct}%)")
    print("=" * 65)

    # Generate Reports
    html_path = reporter.generate_html_report(eval_data, regression_data)
    json_path = reporter.save_json_report(eval_data, regression_data)
    
    print(f"\n[OK] Interactive HTML Dashboard generated: {html_path}")
    print(f"[OK] JSON Report Artifact saved: {json_path}\n")

    if regression_data["is_regression"] and args.fail_on_regression:
        print("[ERROR] Quality regression detected! Exiting with failure status code 1.")
        sys.exit(1)


def compare_baseline_command(args):
    """Compare current metrics against historical baseline."""
    manager = DatasetManager()
    evaluator = LLMEvaluator(cfg=config)
    client = GroqLLMClient(cfg=config)

    test_cases = manager.load_test_cases(sample_size=args.sample)
    eval_data = evaluator.evaluate_batch(test_cases, client)
    baseline = manager.load_baseline()

    reg = evaluator.check_regression(
        current_metrics=eval_data["summary"],
        baseline_metrics=baseline.get("metrics", {}),
        max_allowed_drift_pct=config.max_drift_threshold_pct
    )

    print("\n--- BASELINE DRIFT COMPARISON ---")
    drifts = reg["metric_drifts"]
    print(f"Faithfulness Drift : {drifts['faithfulness_drift_pct']:+.2f}%")
    print(f"Relevancy Drift    : {drifts['relevancy_drift_pct']:+.2f}%")
    print(f"Hallucination Drift: {drifts['hallucination_drift_pct']:+.2f}%")
    print(f"Overall Drift      : {reg['quality_drift_pct']:.2f}%\n")


def main():
    parser = argparse.ArgumentParser(description="LLM Evaluation Pipeline & Quality Regression Runner")
    subparsers = parser.add_subparsers(dest="command", help="Sub-command to execute")

    run_parser = subparsers.add_parser("run-eval", help="Run LLM benchmark evaluation on test dataset")
    run_parser.add_argument("--sample", type=int, default=500, help="Number of test cases to sample (default: 500)")
    run_parser.add_argument("--category", type=str, default=None, help="Filter by specific category")
    run_parser.add_argument("--fail-on-regression", action="store_true", help="Exit with non-zero code if quality regression is detected")

    comp_parser = subparsers.add_parser("compare-baseline", help="Compare current benchmark against historical baseline")
    comp_parser.add_argument("--sample", type=int, default=500, help="Sample size to evaluate")

    args = parser.parse_args()

    if args.command == "run-eval" or args.command is None:
        if args.command is None:
            args.sample = 500
            args.category = None
            args.fail_on_regression = False
        run_evaluation_command(args)
    elif args.command == "compare-baseline":
        compare_baseline_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
