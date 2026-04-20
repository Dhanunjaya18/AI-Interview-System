"""
Domain-specific exceptions for the AI Interview System.
Raising typed exceptions allows clean handler registration in FastAPI.
"""


class InterviewSystemError(Exception):
    """Base exception for all application errors."""
    status_code: int = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class QuestionNotFoundError(InterviewSystemError):
    status_code = 404

    def __init__(self, question_id: str):
        super().__init__(f"Question '{question_id}' not found.")


class SessionNotFoundError(InterviewSystemError):
    status_code = 404

    def __init__(self, session_id: str):
        super().__init__(f"Interview session '{session_id}' not found.")


class InvalidAnswerError(InterviewSystemError):
    status_code = 422

    def __init__(self, reason: str):
        super().__init__(f"Invalid answer: {reason}")


class LLMServiceError(InterviewSystemError):
    status_code = 502

    def __init__(self, detail: str):
        super().__init__(f"LLM service error: {detail}")


class RAGServiceError(InterviewSystemError):
    status_code = 500

    def __init__(self, detail: str):
        super().__init__(f"RAG service error: {detail}")


class EvaluationError(InterviewSystemError):
    status_code = 500

    def __init__(self, detail: str):
        super().__init__(f"Evaluation error: {detail}")
