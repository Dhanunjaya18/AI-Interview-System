"""
Agent Service — Multi-Agent System for interview orchestration.

Agents:
  InterviewerAgent  — selects and presents questions
  EvaluatorAgent    — grades the candidate's answer (wraps EvaluationService)
  FeedbackAgent     — generates actionable improvement suggestions + follow-ups

Each agent has a clearly scoped responsibility and communicates via
plain Python objects (no message-bus complexity needed at this scale).
"""

import logging
import time
from typing import List, Optional

from app.core.config import settings
from app.core.exceptions import EvaluationError, QuestionNotFoundError
from app.models.schemas import (
    DimensionScore,
    EvaluationResult,
    FeedbackResponse,
    Question,
)
from app.services.evaluation_service import EvaluationService
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService
from app.utils.question_loader import QuestionLoader

logger = logging.getLogger(__name__)

# Score → letter grade mapping
_GRADE_THRESHOLDS = [
    (9.0, "A+"), (8.5, "A"), (8.0, "A-"),
    (7.5, "B+"), (7.0, "B"), (6.5, "B-"),
    (6.0, "C+"), (5.5, "C"), (5.0, "C-"),
    (0.0, "D"),
]


def _score_to_grade(score: float) -> str:
    for threshold, grade in _GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "F"


# ─────────────────────────────────────────────────────────────────────────────
# InterviewerAgent
# ─────────────────────────────────────────────────────────────────────────────

class InterviewerAgent:
    """
    Responsible for question selection and presentation.
    
    Strategy:
    - Random selection by default
    - Can be extended to support adaptive difficulty (not yet in scope)
    """

    def __init__(self):
        self._loader = QuestionLoader(settings.QUESTIONS_FILE)

    def get_random_question(self) -> Question:
        return self._loader.get_random()

    def get_question_by_id(self, question_id: str) -> Question:
        q = self._loader.get_by_id(question_id)
        if not q:
            raise QuestionNotFoundError(question_id)
        return q

    def get_all_questions(self) -> List[Question]:
        return self._loader.get_all()

    def get_questions_by_difficulty(self, difficulty: str) -> List[Question]:
        return self._loader.get_by_difficulty(difficulty)

    @property
    def total_questions(self) -> int:
        return len(self._loader.get_all())


# ─────────────────────────────────────────────────────────────────────────────
# EvaluatorAgent
# ─────────────────────────────────────────────────────────────────────────────

class EvaluatorAgent:
    """
    Orchestrates answer evaluation via LLM + RAG.
    Acts as a façade over EvaluationService, adding agent-level logging.
    """

    def __init__(self, llm: LLMService, rag: RAGService):
        self._eval_service = EvaluationService(llm=llm, rag=rag)

    async def evaluate_answer(
        self,
        question: Question,
        answer: str,
    ) -> EvaluationResult:
        """
        Grade the candidate's answer.
        Returns an EvaluationResult with per-dimension scores and observations.
        """
        logger.info(
            f"[EvaluatorAgent] Evaluating answer | question_id={question.id} "
            f"| answer_len={len(answer)}"
        )
        result = await self._eval_service.evaluate(
            question=question.description,
            answer=answer,
            expected_topics=question.expected_topics,
        )
        logger.info(
            f"[EvaluatorAgent] Evaluation done | overall_score={result.overall_score}"
        )
        return result


# ─────────────────────────────────────────────────────────────────────────────
# FeedbackAgent
# ─────────────────────────────────────────────────────────────────────────────

_FEEDBACK_SYSTEM_PROMPT = """You are an expert Staff Engineer providing constructive post-interview feedback.
Your goal is to help the candidate improve their system design skills.

You MUST return ONLY valid JSON — no preamble, no markdown fences.

Output schema:
{
  "suggestions": ["<specific actionable suggestion>", ...],
  "ideal_answer_summary": "<2-4 sentences describing what an ideal answer would cover>",
  "follow_up_questions": ["<follow-up question to deepen thinking>", ...]
}

Rules:
- suggestions: 3-5 specific, actionable improvements the candidate can make
- ideal_answer_summary: concise but complete overview of a strong answer
- follow_up_questions: 2-3 questions that probe deeper understanding
"""


class FeedbackAgent:
    """
    Generates structured, actionable feedback from evaluation results.
    Uses the LLM to enrich raw scores with narrative guidance.
    """

    def __init__(self, llm: LLMService, rag: RAGService):
        self._llm = llm
        self._rag = rag

    async def generate_feedback(
        self,
        session_id: str,
        question: Question,
        answer: str,
        evaluation: EvaluationResult,
    ) -> FeedbackResponse:
        """
        Synthesise a comprehensive feedback response combining:
        - Structured scores from EvaluatorAgent
        - Narrative suggestions from this agent's LLM call
        - Knowledge-base grounded ideal-answer summary
        """
        logger.info(f"[FeedbackAgent] Generating feedback | session={session_id}")
        t0 = time.perf_counter()

        # Retrieve additional context to ground ideal-answer explanation
        retrieved = await self._rag.retrieve(question.description, top_k=3)
        context = self._rag.format_context(retrieved, max_chars=1500)

        user_msg = self._build_feedback_prompt(
            question=question,
            answer=answer,
            evaluation=evaluation,
            context=context,
        )
        messages = [
            {"role": "system", "content": _FEEDBACK_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        try:
            raw = await self._llm.chat_completion_json(messages, temperature=0.4)
        except Exception as exc:
            raise EvaluationError(f"FeedbackAgent LLM call failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000

        suggestions = raw.get("suggestions", [])[:5]
        ideal_summary = raw.get("ideal_answer_summary", "")
        follow_ups = raw.get("follow_up_questions", [])[:3]

        logger.info(
            f"[FeedbackAgent] Feedback generated | latency={latency_ms:.0f}ms"
        )

        return FeedbackResponse(
            session_id=session_id,
            question_id=question.id,
            overall_score=evaluation.overall_score,
            grade=_score_to_grade(evaluation.overall_score),
            dimension_scores=evaluation.dimension_scores,
            strengths=evaluation.strengths,
            weaknesses=evaluation.weaknesses,
            suggestions=suggestions,
            ideal_answer_summary=ideal_summary,
            follow_up_questions=follow_ups,
            evaluation_latency_ms=round(evaluation.evaluation_latency_ms + latency_ms, 2),
            token_usage=evaluation.token_usage,
        )

    # ── Internal ───────────────────────────────────────────────────────────────

    def _build_feedback_prompt(
        self,
        question: Question,
        answer: str,
        evaluation: EvaluationResult,
        context: str,
    ) -> str:
        dim_summary = "\n".join(
            f"  - {d.dimension}: {d.score}/10 — {d.comment}"
            for d in evaluation.dimension_scores
        )
        strengths = "\n".join(f"  + {s}" for s in evaluation.strengths)
        weaknesses = "\n".join(f"  - w" for w in evaluation.weaknesses)

        return (
            f"## Question\n{question.description}\n\n"
            f"## Candidate's Answer\n{answer}\n\n"
            f"## Evaluation Results\n"
            f"Overall Score: {evaluation.overall_score}/10\n\n"
            f"Dimension Scores:\n{dim_summary}\n\n"
            f"Strengths:\n{strengths}\n\n"
            f"Weaknesses:\n{weaknesses}\n\n"
            f"## Reference Knowledge\n{context}\n\n"
            f"Now generate detailed, actionable feedback to help this candidate improve."
        )


# ─────────────────────────────────────────────────────────────────────────────
# AgentOrchestrator — convenience façade
# ─────────────────────────────────────────────────────────────────────────────

class AgentOrchestrator:
    """
    Single entry point used by routes to interact with all agents.
    Instantiated once per application and stored on app.state.
    """

    def __init__(self, rag: RAGService):
        llm = LLMService()
        self.interviewer = InterviewerAgent()
        self.evaluator = EvaluatorAgent(llm=llm, rag=rag)
        self.feedback = FeedbackAgent(llm=llm, rag=rag)
        logger.info("AgentOrchestrator initialised with all three agents.")
