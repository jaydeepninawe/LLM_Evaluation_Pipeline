"""
Dataset loading, filtering, and schema validation module.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from src.config import config

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    is_valid: bool
    total_count: int
    valid_count: int
    invalid_count: int
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_count": self.total_count,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "errors": self.errors
        }


class DatasetValidator:
    REQUIRED_KEYS = {"id", "input", "context", "expected_output", "category"}

    def validate_dataset(self, test_cases: List[Dict[str, Any]]) -> ValidationReport:
        errors = []
        if not isinstance(test_cases, list):
            return ValidationReport(
                is_valid=False,
                total_count=0,
                valid_count=0,
                invalid_count=1,
                errors=["Dataset payload must be a JSON array."]
            )

        seen_ids = set()
        valid_count = 0

        for idx, case in enumerate(test_cases):
            case_id = case.get("id", f"item_{idx}")

            missing = self.REQUIRED_KEYS - set(case.keys())
            if missing:
                errors.append(f"Item [{case_id}] (index {idx}) is missing required keys: {missing}")
                continue

            ctx = case.get("context")
            if not isinstance(ctx, list) or len(ctx) == 0:
                errors.append(f"Item [{case_id}] 'context' must be a non-empty list of text strings.")
                continue

            empty_ctx_items = [i for i, c in enumerate(ctx) if not isinstance(c, str) or len(c.strip()) < 10]
            if empty_ctx_items:
                errors.append(f"Item [{case_id}] has invalid context strings at indices: {empty_ctx_items}")
                continue

            if case_id in seen_ids:
                errors.append(f"Duplicate ID found: '{case_id}' at index {idx}.")
                continue
            seen_ids.add(case_id)

            inp = case.get("input", "")
            if not isinstance(inp, str) or len(inp.strip()) < 5 or len(inp) > 3000:
                errors.append(f"Item [{case_id}] input prompt length ({len(inp)} chars) exceeds bounds (5-3000).")
                continue

            exp = case.get("expected_output", "")
            if not isinstance(exp, str) or len(exp.strip()) < 5:
                errors.append(f"Item [{case_id}] expected_output is too short or invalid.")
                continue

            valid_count += 1

        total_count = len(test_cases)
        invalid_count = total_count - valid_count
        is_valid = invalid_count == 0 and total_count > 0

        return ValidationReport(
            is_valid=is_valid,
            total_count=total_count,
            valid_count=valid_count,
            invalid_count=invalid_count,
            errors=errors
        )


class DatasetManager:

    def __init__(self, dataset_path: Optional[Path] = None, baseline_path: Optional[Path] = None):
        self.dataset_path = dataset_path or config.dataset_path
        self.baseline_path = baseline_path or config.baseline_path
        self.validator = DatasetValidator()

    def load_test_cases(
        self,
        category: Optional[str] = None,
        sample_size: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found at {self.dataset_path}.")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            cases = json.load(f)

        logger.info(f"Loaded {len(cases)} total test cases from {self.dataset_path}")

        if category:
            cases = [c for c in cases if c.get("category") == category]
            logger.info(f"Filtered to {len(cases)} test cases in category '{category}'")

        if sample_size and sample_size > 0:
            cases = cases[:sample_size]

        return cases

    def validate_raw_json(self, raw_json_str: str) -> ValidationReport:
        try:
            data = json.loads(raw_json_str)
            return self.validator.validate_dataset(data)
        except Exception as e:
            return ValidationReport(
                is_valid=False,
                total_count=0,
                valid_count=0,
                invalid_count=1,
                errors=[f"JSON Parsing Error: {str(e)}"]
            )

    def load_baseline(self) -> Dict[str, Any]:
        if not self.baseline_path.exists():
            logger.warning(f"Baseline file not found at {self.baseline_path}.")
            return {
                "metrics": {
                    "faithfulness": 0.85,
                    "answer_relevancy": 0.85,
                    "hallucination": 0.05,
                    "overall_pass_rate": 0.90
                },
                "thresholds": {
                    "max_drift_pct": 5.0
                }
            }

        with open(self.baseline_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def validate_test_case(self, test_case: Dict[str, Any]) -> bool:
        report = self.validator.validate_dataset([test_case])
        return report.is_valid
