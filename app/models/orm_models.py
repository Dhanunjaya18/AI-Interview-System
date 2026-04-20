"""
SQLAlchemy ORM models.
Represents the persistent state of interviews in SQLite/PostgreSQL.
"""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class InterviewSession(Base):
    """
    Represents one complete interview session.
    A session can contain multiple Q&A rounds.
    """
    __tablename__ = "interview_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(20), default="in_progress")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationship — one session → many rounds
    rounds: Mapped[list["InterviewRound"]] = relationship(
        "InterviewRound", back_populates="session", cascade="all, delete-orphan"
    )

    def average_score(self) -> float:
        scores = [r.overall_score for r in self.rounds if r.overall_score is not None]
        return round(sum(scores) / len(scores), 2) if scores else 0.0


class InterviewRound(Base):
    """
    Represents a single question + answer + evaluation within a session.
    """
    __tablename__ = "interview_rounds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("interview_sessions.id", ondelete="CASCADE"), index=True
    )
    question_id: Mapped[str] = mapped_column(String(64))
    question_text: Mapped[str] = mapped_column(Text)
    answer_text: Mapped[str] = mapped_column(Text)
    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    evaluation_json: Mapped[str | None] = mapped_column(Text, nullable=True)   # raw JSON blob
    feedback_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    session: Mapped["InterviewSession"] = relationship("InterviewSession", back_populates="rounds")
