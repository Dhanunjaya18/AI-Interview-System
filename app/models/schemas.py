"""
Pydantic v2 schemas for all API request and response bodies.
These are the contract between the client and the backend.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


# ── Enums ──────────────────────────────────────────────────────────────────────

class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class InterviewStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


# ── Question ───────────────────────────────────────────────────────────────────

class Question(BaseModel):
    id: str
    title: str
    description: str
    difficulty: DifficultyLevel
    category: str
    hints: List[str] = []
    expected_topics: List[str] = []


class QuestionResponse(BaseModel):
    question: Question
    session_id: str
    question_number: int
    total_questions: int


# ── Answer Submission ──────────────────────────────────────────────────────────

class SubmitAnswerRequest(BaseModel):
    session_id: str = Field(..., description="Session UUID from /get-question")
    question_id: str = Field(..., description="Question ID being answered")
    answer: str = Field(..., min_length=10, description="Candidate's answer text")

    @field_validator("answer")
    @classmethod
    def answer_must_be_substantive(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped) < 10:
            raise ValueError("Answer is too short to evaluate meaningfully.")
        return stripped


# ── Evaluation / Scoring ───────────────────────────────────────────────────────

class DimensionScore(BaseModel):
    """Score for a single evaluation dimension."""
    dimension: str
    score: float = Field(..., ge=0, le=10)
    comment: str


class EvaluationResult(BaseModel):
    """Structured output from the Evaluator Agent."""
    overall_score: float = Field(..., ge=0, le=10, description="Aggregate score out of 10")
    dimension_scores: List[DimensionScore]
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    retrieved_context_used: bool = False
    evaluation_latency_ms: float = 0.0
    token_usage: dict = Field(default_factory=dict)


# ── Feedback ───────────────────────────────────────────────────────────────────

class FeedbackResponse(BaseModel):
    """Output from the Feedback Agent."""
    session_id: str
    question_id: str
    overall_score: float
    grade: str                          # e.g. "B+", "A", "C"
    dimension_scores: List[DimensionScore]
    strengths: List[str]
    weaknesses: List[str]
    suggestions: List[str]
    ideal_answer_summary: str
    follow_up_questions: List[str]
    evaluation_latency_ms: float
    token_usage: dict


# ── Session ────────────────────────────────────────────────────────────────────

class SessionSummary(BaseModel):
    session_id: str
    status: InterviewStatus
    questions_attempted: int
    average_score: float
    created_at: datetime
    completed_at: Optional[datetime] = None


# ── Health ─────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    rag_index_loaded: bool
    metrics: dict


# ── Error ──────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    detail: str
    error_code: Optional[str] = None
    request_id: Optional[str] = None
