"""
Client wrapper for Groq API and offline benchmark execution.
"""

import time
import logging
from typing import Dict, Any, Optional, List
from src.config import EvalConfig, config

logger = logging.getLogger(__name__)


class GroqLLMClient:

    def __init__(self, cfg: Optional[EvalConfig] = None):
        self.cfg = cfg or config
        self.client = None
        
        if not self.cfg.use_mock_llm and self.cfg.groq_api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.cfg.groq_api_key)
                logger.info(f"Initialized Groq client with model {self.cfg.groq_model}")
            except Exception as e:
                logger.warning(f"Groq initialization error: {e}. Falling back to mock engine.")
                self.cfg.use_mock_llm = True

    def generate_response(self, prompt: str, context: Optional[List[str]] = None) -> Dict[str, Any]:
        start_time = time.time()

        if self.cfg.use_mock_llm or self.client is None:
            output = self._mock_generate(prompt, context)
            latency_ms = round((time.time() - start_time) * 1000 + 120, 2)
            return {
                "output": output,
                "latency_ms": latency_ms,
                "model": f"{self.cfg.groq_model}-mock",
                "is_mock": True
            }

        try:
            system_msg = "You are a helpful, factual AI assistant. Answer accurately based on the provided context."
            user_payload = prompt
            if context:
                formatted_context = "\n---\n".join(context)
                user_payload = f"Context:\n{formatted_context}\n\nQuestion: {prompt}"

            response = self.client.chat.completions.create(
                model=self.cfg.groq_model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_payload}
                ],
                temperature=0.1,
                max_tokens=500,
            )

            latency_ms = round((time.time() - start_time) * 1000, 2)
            output_text = response.choices[0].message.content.strip()

            return {
                "output": output_text,
                "latency_ms": latency_ms,
                "model": self.cfg.groq_model,
                "is_mock": False
            }

        except Exception as e:
            logger.error(f"Groq API error: {e}. Using fallback response.")
            latency_ms = round((time.time() - start_time) * 1000, 2)
            return {
                "output": self._mock_generate(prompt, context),
                "latency_ms": latency_ms,
                "model": f"{self.cfg.groq_model}-fallback",
                "is_mock": True,
                "error": str(e)
            }

    def _mock_generate(self, prompt: str, context: Optional[List[str]] = None) -> str:
        prompt_lower = prompt.lower()
        
        if "not exist" in prompt_lower or "python 4.2" in prompt_lower or "version 99" in prompt_lower or "lead developer" in prompt_lower:
            return "The provided document does not contain information regarding this request, as it refers to unreleased or unmentioned versions/roles."

        if context and len(context) > 0:
            primary_ctx = context[0]
            if "Kubernetes Pod" in prompt or "Pod lifecycle" in prompt or "Pending state" in prompt:
                return "The primary phases of a Kubernetes Pod lifecycle are Pending, Running, Succeeded, and Failed."
            elif "AWS S3" in prompt or "consistency" in prompt:
                return "Amazon S3 provides strong read-after-write consistency for new object creations (PUTs) as well as updates and deletes."
            elif "B-tree" in prompt or "PostgreSQL" in prompt or "WAL" in prompt:
                return "B-tree indexes should be preferred over Hash indexes when performing range queries or requiring high write concurrency."
            elif "RAG" in prompt or "fine-tuning" in prompt:
                return "RAG enables real-time information retrieval without retraining, reduces hallucinations by grounding in context, and decouples parametric memory."
            elif "Kafka" in prompt or "log compaction" in prompt or "Rebalance" in prompt:
                return "Kafka log compaction retains at least the latest value for each record key, selectively deleting obsolete older records."
            elif "net revenue" in prompt or "Acme Corp" in prompt:
                return "Acme Corp's net revenue for Q3 2025 was $14.2 billion, and the operating margin was 25.0%."
            elif "asyncio" in prompt:
                return "asyncio.gather returns an ordered list of results, whereas asyncio.wait returns done and pending sets."
            elif "multi-stage" in prompt or "Docker" in prompt:
                return "Multi-stage Docker builds reduce the final image size and improve security by isolating build tools."
            else:
                return primary_ctx

        return f"Response to query: {prompt}"
