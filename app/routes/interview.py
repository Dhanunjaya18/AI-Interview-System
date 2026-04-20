"""
Interview Router — core API endpoints for the interview workflow.

Endpoints:
  GET  /api/v1/get-question          → fetch a question and start/resume session
  POST /api/v1/submit-answer         → submit an answer for evaluation
  GET  /api/v1/feedback/{session_id} → get full structured feedback
  GET  /api/v1/session/{session_id}  → session summary
  GET  /api/v1/questions             → list all questions (for debugging)
"""

import json
import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.exceptions import (
    EvaluationError,
    InterviewSystemError,
    InvalidAnswerError,
    QuestionNotFoundError,
    SessionNotFoundError,
)
from app.models.orm_models import InterviewRound, InterviewSession
from app.models.schemas import (
    DifficultyLevel,
    FeedbackResponse,
    QuestionResponse,
    SessionSummary,
    SubmitAnswerRequest,
    InterviewStatus,
)
from app.services.agent_service import AgentOrchestrator
from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_orchestrator(request: Request) -> AgentOrchestrator:
    """
    FastAPI dependency: retrieve or lazily create the AgentOrchestrator
    stored on app.state. This keeps the orchestrator as a singleton.

    Handles the case where rag_service may not yet be on state (test env)
    by falling back to a no-op RAG service.
    """
    if not hasattr(request.app.state, "orchestrator"):
        rag = getattr(request.app.state, "rag_service", None)
        if rag is None:
            # Fallback: create a no-op RAG (used in test environments)
            from app.services.rag_service import RAGService
            rag = RAGService()
            request.app.state.rag_service = rag
        request.app.state.orchestrator = AgentOrchestrator(rag=rag)
    return request.app.state.orchestrator


def _handle_domain_error(exc: InterviewSystemError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.message)


# ─────────────────────────────────────────────────────────────────────────────
# GET /get-question
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/get-question", response_model=QuestionResponse, summary="Get a system design question")
async def get_question(
    request: Request,
    difficulty: Optional[DifficultyLevel] = Query(None, description="Filter by difficulty"),
    question_id: Optional[str] = Query(None, description="Request a specific question"),
    session_id: Optional[str] = Query(None, description="Resume an existing session"),
    db: AsyncSession = Depends(get_db),
    orchestrator: AgentOrchestrator = Depends(_get_orchestrator),
):
    """
    Returns a system design question and creates or resumes an interview session.

    - Omit `question_id` for a random question.
    - Pass `difficulty=hard|medium|easy` to filter.
    - Pass `session_id` to continue an existing session.
    """
    try:
        # Select question
        if question_id:
            question = orchestrator.interviewer.get_question_by_id(question_id)
        elif difficulty:
            questions = orchestrator.interviewer.get_questions_by_difficulty(difficulty.value)
            if not questions:
                raise HTTPException(status_code=404, detail=f"No questions found for difficulty '{difficulty}'")
            import random
            question = random.choice(questions)
        else:
            question = orchestrator.interviewer.get_random_question()

        # Create or validate session
        if session_id:
            existing = await db.get(InterviewSession, session_id)
            if not existing:
                raise SessionNotFoundError(session_id)
            session = existing
        else:
            session_id = str(uuid.uuid4())
            session = InterviewSession(id=session_id, status="in_progress")
            db.add(session)
            await db.flush()

        # Count rounds to display question number
        from sqlalchemy import select, func
        q_count = await db.execute(
            select(func.count()).where(InterviewRound.session_id == session_id)
        )
        attempts = q_count.scalar() or 0

        logger.info(
            f"Serving question | id={question.id} | difficulty={question.difficulty} "
            f"| session={session_id} | attempt#{attempts + 1}"
        )

        return QuestionResponse(
            question=question,
            session_id=session_id,
            question_number=attempts + 1,
            total_questions=orchestrator.interviewer.total_questions,
        )

    except (QuestionNotFoundError, SessionNotFoundError) as exc:
        raise _handle_domain_error(exc)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Unexpected error in get_question: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to retrieve question.")


# ─────────────────────────────────────────────────────────────────────────────
# POST /submit-answer
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/submit-answer", response_model=FeedbackResponse, summary="Submit an answer for evaluation")
async def submit_answer(
    request: Request,
    body: SubmitAnswerRequest,
    db: AsyncSession = Depends(get_db),
    orchestrator: AgentOrchestrator = Depends(_get_orchestrator),
):
    """
    Submit a candidate answer for a given question.
    
    The pipeline:
    1. Validate session
    2. Fetch question details
    3. EvaluatorAgent scores the answer (RAG + LLM)
    4. FeedbackAgent generates suggestions
    5. Persist round to DB
    6. Return FeedbackResponse
    """
    # ── Validate session ───────────────────────────────────────────────────────
    session = await db.get(InterviewSession, body.session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{body.session_id}' not found.")
    if session.status == "completed":
        raise HTTPException(status_code=409, detail="This session is already completed.")

    # ── Answer length guard ────────────────────────────────────────────────────
    if len(body.answer.strip()) < settings.MIN_ANSWER_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Answer must be at least {settings.MIN_ANSWER_LENGTH} characters.",
        )

    # ── Fetch question ─────────────────────────────────────────────────────────
    try:
        question = orchestrator.interviewer.get_question_by_id(body.question_id)
    except QuestionNotFoundError as exc:
        raise _handle_domain_error(exc)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    try:
        evaluation = await orchestrator.evaluator.evaluate_answer(
            question=question,
            answer=body.answer,
        )
    except EvaluationError as exc:
        raise _handle_domain_error(exc)

    # ── Generate feedback ──────────────────────────────────────────────────────
    try:
        feedback = await orchestrator.feedback.generate_feedback(
            session_id=body.session_id,
            question=question,
            answer=body.answer,
            evaluation=evaluation,
        )
    except EvaluationError as exc:
        raise _handle_domain_error(exc)

    # ── Persist round ──────────────────────────────────────────────────────────
    round_record = InterviewRound(
        session_id=body.session_id,
        question_id=body.question_id,
        question_text=question.description,
        answer_text=body.answer,
        overall_score=evaluation.overall_score,
        evaluation_json=json.dumps(evaluation.model_dump()),
        feedback_json=json.dumps(feedback.model_dump()),
    )
    db.add(round_record)
    await db.flush()

    logger.info(
        f"Round persisted | session={body.session_id} | question={body.question_id} "
        f"| score={evaluation.overall_score}"
    )

    return feedback


# ─────────────────────────────────────────────────────────────────────────────
# GET /feedback/{session_id}
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/feedback/{session_id}", summary="Get latest feedback for a session")
async def get_feedback(
    session_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Returns the feedback from the most recent round in the given session.
    Useful for clients that want to poll feedback asynchronously.
    """
    from sqlalchemy import select

    result = await db.execute(
        select(InterviewRound)
        .where(InterviewRound.session_id == session_id)
        .order_by(InterviewRound.created_at.desc())
        .limit(1)
    )
    latest = result.scalars().first()

    if not latest:
        raise HTTPException(
            status_code=404,
            detail=f"No rounds found for session '{session_id}'.",
        )

    if not latest.feedback_json:
        raise HTTPException(
            status_code=404,
            detail="Feedback not yet available for this round.",
        )

    return json.loads(latest.feedback_json)


# ─────────────────────────────────────────────────────────────────────────────
# GET /session/{session_id}
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/session/{session_id}", response_model=SessionSummary, summary="Get session summary")
async def get_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Return a high-level summary of the interview session."""
    session = await db.get(InterviewSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    # Eagerly load rounds for average calculation
    from sqlalchemy import select
    result = await db.execute(
        select(InterviewRound).where(InterviewRound.session_id == session_id)
    )
    rounds = result.scalars().all()
    scores = [r.overall_score for r in rounds if r.overall_score is not None]

    return SessionSummary(
        session_id=session_id,
        status=InterviewStatus(session.status),
        questions_attempted=len(rounds),
        average_score=round(sum(scores) / len(scores), 2) if scores else 0.0,
        created_at=session.created_at,
        completed_at=session.completed_at,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /questions — debug/admin endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/questions", summary="List all questions")
async def list_questions(
    request: Request,
    difficulty: Optional[DifficultyLevel] = Query(None),
    orchestrator: AgentOrchestrator = Depends(_get_orchestrator),
):
    """List all available questions (optionally filtered by difficulty)."""
    if difficulty:
        qs = orchestrator.interviewer.get_questions_by_difficulty(difficulty.value)
    else:
        qs = orchestrator.interviewer.get_all_questions()

    return {
        "total": len(qs),
        "questions": [q.model_dump() for q in qs],
    }
