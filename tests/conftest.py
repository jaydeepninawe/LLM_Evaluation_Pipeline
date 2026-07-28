"""
Pytest configuration and shared fixtures for LLM evaluation test suite.
"""

import pytest
from src.config import EvalConfig
from src.llm_client import GroqLLMClient
from src.dataset_manager import DatasetManager
from src.evaluator import LLMEvaluator


@pytest.fixture
def mock_config():
    """Returns test config configured for mock execution."""
    cfg = EvalConfig()
    cfg.use_mock_llm = True
    return cfg


@pytest.fixture
def llm_client(mock_config):
    """Returns initialized mock GroqLLMClient."""
    return GroqLLMClient(cfg=mock_config)


@pytest.fixture
def dataset_manager():
    """Returns DatasetManager instance."""
    return DatasetManager()


@pytest.fixture
def evaluator(mock_config):
    """Returns LLMEvaluator instance."""
    return LLMEvaluator(cfg=mock_config)


@pytest.fixture
def sample_test_case():
    """Fixture returning a single sample test case."""
    return {
        "id": "eval_test_01",
        "input": "What are the phases of a Kubernetes Pod lifecycle?",
        "context": [
            "A Kubernetes Pod follows a defined lifecycle starting from Pending, moving to Running, and terminating in Succeeded or Failed."
        ],
        "expected_output": "The primary phases are Pending, Running, Succeeded, and Failed.",
        "category": "rag_qa"
    }
