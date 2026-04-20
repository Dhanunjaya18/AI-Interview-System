"""
Evaluation Service — orchestrates LLM-based answer scoring.

Evaluation dimensions (aligned with real system design interviews at FAANG):
  1. Scalability
  2. Database Design
  3. API Design
  4. Caching Strategy
  5. Fault Tolerance & Reliability

Each dimension is scored 0-10 by the LLM, then a weighted average produces
the overall score.
"""

import json
import logging
import time
from typing import Any, Dict, List, Tuple

from app.core.config import settings
from app.core.exceptions import EvaluationError
from app.models.schemas import DimensionScore, EvaluationResult
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

# Dimension weights must sum to 1.0
DIMENSION_WEIGHTS: Dict[str, float] = {
    "Scalability": 0.25,
    "Database Design": 0.20,
    "API Design": 0.15,
    "Caching Strategy": 0.20,
    "Fault Tolerance": 0.20,
}

SYSTEM_PROMPT = """You are a Staff Engineer at a top-tier tech company conducting a system design interview.
Your job is to fairly and rigorously evaluate a candidate's system design answer.

You MUST return ONLY valid JSON — no preamble, no markdown fences.

Evaluation criteria:
- Scalability: horizontal scaling, load balancing, stateless services, sharding
- Database Design: choice of DB type, schema design, indexing, normalization vs denormalization
- API Design: RESTful or gRPC conventions, versioning, pagination, error codes
- Caching Strategy: where to cache (CDN, application, DB), eviction policies, cache invalidation
- Fault Tolerance: redundancy, circuit breakers, retries, graceful degradation, monitoring

Score each dimension from 0 to 10 with one decimal precision.
Identify up to 3 specific strengths and 3 specific weaknesses in the answer.

Output schema:
{
  "dimension_scores": [
    {"dimension": "<name>", "score": <0-10>, "comment": "<1-2 sentences>"},
    ...
  ],
  "strengths": ["<strength 1>", ...],
  "weaknesses": ["<weakness 1>", ...]
}"""


class EvaluationService:
    """
    Evaluates a candidate's system design answer using RAG + LLM.
    """

    def __init__(self, llm: LLMService, rag: RAGService):
        self._llm = llm
        self._rag = rag

    async def evaluate(
        self,
        question: str,
        answer: str,
        expected_topics: List[str] | None = None,
    ) -> EvaluationResult:
        """
        Full evaluation pipeline:
          1. Retrieve relevant knowledge-base context via RAG
          2. Build evaluation prompt
          3. Call LLM with JSON mode
          4. Parse + validate response
          5. Compute weighted overall score
          6. Return EvaluationResult
        """
        t0 = time.perf_counter()

        # ── Step 1: RAG retrieval ──────────────────────────────────────────────
        retrieved = await self._rag.retrieve(f"{question}\n{answer}")
        context = self._rag.format_context(retrieved)
        context_used = bool(retrieved)

        # ── Step 2: Build evaluation messages ─────────────────────────────────
        user_message = self._build_evaluation_prompt(
            question=question,
            answer=answer,
            context=context,
            expected_topics=expected_topics or [],
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        # ── Step 3: LLM call ───────────────────────────────────────────────────
        try:
            raw_result = await self._llm.chat_completion_json(messages, temperature=0.1)
        except Exception as exc:
            raise EvaluationError(f"LLM evaluation call failed: {exc}") from exc

        # ── Step 4: Parse + validate ───────────────────────────────────────────
        try:
            dim_scores = self._parse_dimension_scores(raw_result)
            strengths = raw_result.get("strengths", [])[:5]
            weaknesses = raw_result.get("weaknesses", [])[:5]
        except (KeyError, TypeError, ValueError) as exc:
            logger.error(f"Malformed evaluation response: {raw_result}")
            raise EvaluationError(f"Could not parse evaluation response: {exc}") from exc

        # ── Step 5: Weighted overall score ────────────────────────────────────
        overall = self._compute_overall_score(dim_scores)

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"Evaluation complete | score={overall}/10 | "
            f"latency={latency_ms:.0f}ms | rag_used={context_used}"
        )

        return EvaluationResult(
            overall_score=overall,
            dimension_scores=dim_scores,
            strengths=strengths,
            weaknesses=weaknesses,
            retrieved_context_used=context_used,
            evaluation_latency_ms=round(latency_ms, 2),
        )

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _build_evaluation_prompt(
        self,
        question: str,
        answer: str,
        context: str,
        expected_topics: List[str],
    ) -> str:
        topics_hint = (
            f"\n\nExpected topics to cover: {', '.join(expected_topics)}"
            if expected_topics
            else ""
        )
        return (
            f"## Interview Question\n{question}"
            f"{topics_hint}"
            f"\n\n## Candidate's Answer\n{answer}"
            f"\n\n## Reference Knowledge (from knowledge base)\n{context}"
            f"\n\nPlease evaluate the candidate's answer based on the criteria above."
        )

    def _parse_dimension_scores(self, raw: Dict[str, Any]) -> List[DimensionScore]:
        scores = []
        for item in raw.get("dimension_scores", []):
            scores.append(
                DimensionScore(
                    dimension=str(item["dimension"]),
                    score=round(float(item["score"]), 1),
                    comment=str(item.get("comment", "")),
                )
            )
        return scores

    def _compute_overall_score(self, dim_scores: List[DimensionScore]) -> float:
        """
        Compute weighted average.
        Dimensions not in DIMENSION_WEIGHTS get equal weight among unknowns.
        """
        weighted_sum = 0.0
        total_weight = 0.0

        for ds in dim_scores:
            weight = DIMENSION_WEIGHTS.get(ds.dimension, 0.1)
            weighted_sum += ds.score * weight
            total_weight += weight

        if total_weight == 0:
            return 0.0

        raw_score = weighted_sum / total_weight
        return round(min(raw_score, settings.MAX_SCORE), 1)
