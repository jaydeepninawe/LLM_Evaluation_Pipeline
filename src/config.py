"""
Configuration settings for the LLM Evaluation Pipeline.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class EvalConfig:
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    
    use_mock_llm: bool = field(
        default_factory=lambda: os.getenv("USE_MOCK_LLM", "true").lower() in ("true", "1", "yes")
    )
    
    dataset_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "eval_dataset.json")
    baseline_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "baseline_metrics.json")
    report_dir: Path = field(default_factory=lambda: BASE_DIR / "reports")
    
    faithfulness_threshold: float = field(
        default_factory=lambda: float(os.getenv("FAITHFULNESS_THRESHOLD", "0.80"))
    )
    answer_relevancy_threshold: float = field(
        default_factory=lambda: float(os.getenv("ANSWER_RELEVANCY_THRESHOLD", "0.80"))
    )
    hallucination_threshold: float = field(
        default_factory=lambda: float(os.getenv("HALLUCINATION_THRESHOLD", "0.15"))
    )
    
    max_drift_threshold_pct: float = field(
        default_factory=lambda: float(os.getenv("MAX_DRIFT_THRESHOLD_PCT", "5.0"))
    )
    
    def validate(self) -> bool:
        if not self.use_mock_llm and not self.groq_api_key:
            return False
        return True


config = EvalConfig()
