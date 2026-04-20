"""
Integration tests for the AI Interview System API.
All OpenAI calls are mocked — no API keys required.
FAISS not needed — RAGService runs in no-op mode.
"""

import json
import os
import uuid
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# ── Environment must be set before any app import ─────────────────────────────
os.environ["OPENAI_API_KEY"] = "sk-test-key-not-real"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./data/test_suite.db"
os.environ["LOG_FILE"] = "logs/test.log"
os.environ["ENVIRONMENT"] = "test"

# ── Constants ─────────────────────────────────────────────────────────────────

EVAL_PAYLOAD = json.dumps({
    "dimension_scores": [
        {"dimension": "Scalability",      "score": 7.5, "comment": "Good horizontal scaling."},
        {"dimension": "Database Design",  "score": 8.0, "comment": "Correct DB choice."},
        {"dimension": "API Design",       "score": 6.5, "comment": "Missing versioning."},
        {"dimension": "Caching Strategy", "score": 9.0, "comment": "Excellent cache-aside."},
        {"dimension": "Fault Tolerance",  "score": 7.0, "comment": "Covered replication."},
    ],
    "strengths": ["Strong caching strategy", "Read-heavy workload recognised"],
    "weaknesses": ["API versioning missing", "Circuit breaker not mentioned"],
})

FEEDBACK_PAYLOAD = json.dumps({
    "suggestions": [
        "Add API versioning for backward compatibility.",
        "Implement circuit breaker to prevent cascade failures.",
        "Use CDN for static assets.",
    ],
    "ideal_answer_summary": (
        "An ideal answer covers horizontal scaling, Redis caching, "
        "PostgreSQL replicas, circuit breakers, and CDN."
    ),
    "follow_up_questions": [
        "How would you handle cache stampede during peak traffic?",
        "What consistency model between cache and DB would you use?",
    ],
})

LONG_ANSWER = (
    "I would design this using a microservices architecture with horizontal scaling. "
    "For storage, PostgreSQL with read replicas handles relational data; Redis provides "
    "a cache-aside layer with LRU eviction and TTL-based invalidation. For fault tolerance, "
    "circuit breakers prevent cascade failures and retry logic with exponential backoff handles "
    "transient errors. The REST API uses versioning conventions with pagination and HTTP codes."
)


# ── Shared mock factories ─────────────────────────────────────────────────────

def _make_mock_rag():
    rag = MagicMock()
    rag.is_ready = True
    rag.retrieve = AsyncMock(return_value=[("Use Redis with LRU eviction.", 0.1)])
    rag.format_context = MagicMock(return_value="[Context]\nUse Redis with LRU eviction.")
    return rag


def _make_mock_openai_client():
    call_count = {"n": 0}
    mock = MagicMock()

    async def mock_chat(**kwargs):
        call_count["n"] += 1
        content = EVAL_PAYLOAD if call_count["n"] % 2 == 1 else FEEDBACK_PAYLOAD
        choice = MagicMock()
        choice.message.content = content
        resp = MagicMock()
        resp.choices = [choice]
        resp.usage.prompt_tokens = 500
        resp.usage.completion_tokens = 300
        return resp

    async def mock_embed(**kwargs):
        resp = MagicMock()
        resp.data = [MagicMock(embedding=[0.01] * 1536)]
        resp.usage.total_tokens = 10
        return resp

    mock.chat.completions.create = mock_chat
    mock.embeddings.create = mock_embed
    return mock


# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def app_client() -> AsyncGenerator[AsyncClient, None]:
    """
    Test client strategy:
    1. Patch AsyncOpenAI before importing the app
    2. Create the FastAPI app
    3. Manually create DB tables via engine (bypass lifespan)
    4. Inject mock RAG service directly onto app.state before first request
    5. The _get_orchestrator dependency uses getattr(state, "rag_service", None)
       so it picks up our injected mock on first call
    """
    with patch("app.services.llm_service.AsyncOpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = _make_mock_openai_client()

        from app.main import create_application
        from app.core.database import engine, Base

        app = create_application()

        # Pre-seed the app state with a mock RAG service BEFORE any request
        # Starlette State supports attribute assignment at any time
        mock_rag = _make_mock_rag()
        app.state.rag_service = mock_rag

        # Create DB schema directly (no lifespan needed)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            yield client

        # Cleanup DB file after test
        try:
            os.remove("data/test_suite.db")
        except FileNotFoundError:
            pass


# ── Test helpers ──────────────────────────────────────────────────────────────

async def _get_q(client: AsyncClient):
    """Fetch a random question → (session_id, question_id)."""
    r = await client.get("/api/v1/get-question")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}: {r.text}"
    d = r.json()
    return d["session_id"], d["question"]["id"]


async def _submit(client, sid, qid, answer=LONG_ANSWER):
    return await client.post("/api/v1/submit-answer", json={
        "session_id": sid, "question_id": qid, "answer": answer,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Health / Observability
# ─────────────────────────────────────────────────────────────────────────────

class TestHealth:
    async def test_health_200(self, app_client):
        r = await app_client.get("/api/v1/health")
        assert r.status_code == 200

    async def test_health_schema(self, app_client):
        d = (await app_client.get("/api/v1/health")).json()
        assert d["status"] == "ok"
        assert "version" in d
        assert "rag_index_loaded" in d
        assert "metrics" in d

    async def test_rag_ready_flag(self, app_client):
        d = (await app_client.get("/api/v1/health")).json()
        assert d["rag_index_loaded"] is True  # mock.is_ready = True

    async def test_request_id_header(self, app_client):
        r = await app_client.get("/api/v1/health")
        assert "x-request-id" in r.headers

    async def test_latency_header(self, app_client):
        r = await app_client.get("/api/v1/health")
        assert "x-response-time-ms" in r.headers
        assert float(r.headers["x-response-time-ms"]) >= 0

    async def test_metrics_endpoint(self, app_client):
        r = await app_client.get("/api/v1/metrics")
        assert r.status_code == 200
        d = r.json()
        assert "uptime_seconds" in d
        assert "endpoints" in d

    async def test_ping(self, app_client):
        r = await app_client.get("/api/v1/ping")
        assert r.status_code == 200
        assert r.json()["pong"] is True


# ─────────────────────────────────────────────────────────────────────────────
# Question Engine
# ─────────────────────────────────────────────────────────────────────────────

class TestGetQuestion:
    async def test_random_question_200(self, app_client):
        assert (await app_client.get("/api/v1/get-question")).status_code == 200

    async def test_response_structure(self, app_client):
        d = (await app_client.get("/api/v1/get-question")).json()
        for field in ("question", "session_id", "question_number", "total_questions"):
            assert field in d
        assert d["total_questions"] == 25

    async def test_question_fields(self, app_client):
        q = (await app_client.get("/api/v1/get-question")).json()["question"]
        for field in ("id", "title", "description", "difficulty", "category",
                      "hints", "expected_topics"):
            assert field in q
        assert q["difficulty"] in ("easy", "medium", "hard")

    async def test_hints_is_list(self, app_client):
        q = (await app_client.get("/api/v1/get-question")).json()["question"]
        assert isinstance(q["hints"], list)
        assert isinstance(q["expected_topics"], list)

    async def test_get_by_specific_id(self, app_client):
        r = await app_client.get("/api/v1/get-question?question_id=sd-001")
        assert r.status_code == 200
        assert r.json()["question"]["id"] == "sd-001"

    async def test_invalid_id_returns_404(self, app_client):
        r = await app_client.get("/api/v1/get-question?question_id=sd-9999-bad")
        assert r.status_code == 404

    async def test_filter_hard_questions(self, app_client):
        r = await app_client.get("/api/v1/get-question?difficulty=hard")
        assert r.status_code == 200
        assert r.json()["question"]["difficulty"] == "hard"

    async def test_filter_medium_questions(self, app_client):
        r = await app_client.get("/api/v1/get-question?difficulty=medium")
        assert r.status_code == 200
        assert r.json()["question"]["difficulty"] == "medium"

    async def test_session_id_is_uuid(self, app_client):
        sid = (await app_client.get("/api/v1/get-question")).json()["session_id"]
        # Validates UUID format; raises ValueError if not a UUID
        assert str(uuid.UUID(sid)) == sid

    async def test_session_persisted(self, app_client):
        # Fetching the same session_id twice should return the same session
        sid = (await app_client.get("/api/v1/get-question")).json()["session_id"]
        r2 = await app_client.get(f"/api/v1/get-question?session_id={sid}")
        assert r2.status_code == 200
        assert r2.json()["session_id"] == sid

    async def test_list_all_questions(self, app_client):
        d = (await app_client.get("/api/v1/questions")).json()
        assert d["total"] >= 25
        assert len(d["questions"]) == d["total"]

    async def test_list_filter_by_difficulty(self, app_client):
        d = (await app_client.get("/api/v1/questions?difficulty=hard")).json()
        assert d["total"] > 0
        for q in d["questions"]:
            assert q["difficulty"] == "hard"


# ─────────────────────────────────────────────────────────────────────────────
# Answer Submission & LLM Evaluation
# ─────────────────────────────────────────────────────────────────────────────

class TestSubmitAnswer:
    async def test_valid_answer_200(self, app_client):
        sid, qid = await _get_q(app_client)
        r = await _submit(app_client, sid, qid)
        assert r.status_code == 200

    async def test_all_feedback_fields_present(self, app_client):
        sid, qid = await _get_q(app_client)
        d = (await _submit(app_client, sid, qid)).json()
        required = (
            "session_id", "question_id", "overall_score", "grade",
            "dimension_scores", "strengths", "weaknesses",
            "suggestions", "ideal_answer_summary", "follow_up_questions",
            "evaluation_latency_ms",
        )
        for f in required:
            assert f in d, f"Missing field: {f}"

    async def test_score_within_range(self, app_client):
        sid, qid = await _get_q(app_client)
        score = (await _submit(app_client, sid, qid)).json()["overall_score"]
        assert 0.0 <= score <= 10.0

    async def test_grade_is_letter_grade(self, app_client):
        sid, qid = await _get_q(app_client)
        grade = (await _submit(app_client, sid, qid)).json()["grade"]
        assert isinstance(grade, str)
        assert 1 <= len(grade) <= 2

    async def test_five_dimension_scores(self, app_client):
        sid, qid = await _get_q(app_client)
        dims = (await _submit(app_client, sid, qid)).json()["dimension_scores"]
        assert len(dims) == 5
        for ds in dims:
            assert "dimension" in ds
            assert "score" in ds
            assert 0 <= ds["score"] <= 10

    async def test_strengths_and_weaknesses_are_lists(self, app_client):
        sid, qid = await _get_q(app_client)
        d = (await _submit(app_client, sid, qid)).json()
        assert isinstance(d["strengths"], list)
        assert isinstance(d["weaknesses"], list)

    async def test_suggestions_populated(self, app_client):
        sid, qid = await _get_q(app_client)
        suggestions = (await _submit(app_client, sid, qid)).json()["suggestions"]
        assert isinstance(suggestions, list)
        assert len(suggestions) >= 1

    async def test_follow_up_questions_present(self, app_client):
        sid, qid = await _get_q(app_client)
        fups = (await _submit(app_client, sid, qid)).json()["follow_up_questions"]
        assert isinstance(fups, list)
        assert len(fups) >= 1

    async def test_short_answer_rejected_422(self, app_client):
        sid, qid = await _get_q(app_client)
        r = await _submit(app_client, sid, qid, answer="ok")
        assert r.status_code == 422

    async def test_whitespace_only_answer_rejected(self, app_client):
        sid, qid = await _get_q(app_client)
        r = await _submit(app_client, sid, qid, answer="   ")
        assert r.status_code == 422

    async def test_invalid_session_returns_404(self, app_client):
        r = await _submit(app_client, str(uuid.uuid4()), "sd-001")
        assert r.status_code == 404

    async def test_invalid_question_returns_404(self, app_client):
        sid, _ = await _get_q(app_client)
        r = await _submit(app_client, sid, "sd-9999-doesnotexist")
        assert r.status_code == 404

    async def test_session_id_echoed_in_response(self, app_client):
        sid, qid = await _get_q(app_client)
        d = (await _submit(app_client, sid, qid)).json()
        assert d["session_id"] == sid

    async def test_question_id_echoed_in_response(self, app_client):
        sid, qid = await _get_q(app_client)
        d = (await _submit(app_client, sid, qid)).json()
        assert d["question_id"] == qid


# ─────────────────────────────────────────────────────────────────────────────
# Feedback & Session Management
# ─────────────────────────────────────────────────────────────────────────────

class TestFeedbackAndSession:
    async def test_feedback_200_after_submission(self, app_client):
        sid, qid = await _get_q(app_client)
        await _submit(app_client, sid, qid)
        r = await app_client.get(f"/api/v1/feedback/{sid}")
        assert r.status_code == 200

    async def test_feedback_has_score(self, app_client):
        sid, qid = await _get_q(app_client)
        await _submit(app_client, sid, qid)
        d = (await app_client.get(f"/api/v1/feedback/{sid}")).json()
        assert "overall_score" in d

    async def test_feedback_unknown_session_404(self, app_client):
        r = await app_client.get(f"/api/v1/feedback/{uuid.uuid4()}")
        assert r.status_code == 404

    async def test_session_summary_200(self, app_client):
        sid, qid = await _get_q(app_client)
        await _submit(app_client, sid, qid)
        r = await app_client.get(f"/api/v1/session/{sid}")
        assert r.status_code == 200

    async def test_session_summary_schema(self, app_client):
        sid, qid = await _get_q(app_client)
        await _submit(app_client, sid, qid)
        d = (await app_client.get(f"/api/v1/session/{sid}")).json()
        assert d["session_id"] == sid
        assert d["questions_attempted"] == 1
        assert 0.0 <= d["average_score"] <= 10.0
        assert "status" in d
        assert "created_at" in d

    async def test_session_missing_returns_404(self, app_client):
        r = await app_client.get(f"/api/v1/session/{uuid.uuid4()}")
        assert r.status_code == 404

    async def test_multiple_rounds_counted(self, app_client):
        """Two answers in one session → questions_attempted = 2."""
        sid, qid1 = await _get_q(app_client)
        qid2 = "sd-002" if qid1 != "sd-002" else "sd-003"
        await _submit(app_client, sid, qid1)
        await _submit(app_client, sid, qid2)
        d = (await app_client.get(f"/api/v1/session/{sid}")).json()
        assert d["questions_attempted"] == 2

    async def test_average_score_updates(self, app_client):
        """Average score should reflect multiple rounds."""
        sid, qid1 = await _get_q(app_client)
        qid2 = "sd-004" if qid1 != "sd-004" else "sd-005"
        await _submit(app_client, sid, qid1)
        await _submit(app_client, sid, qid2)
        d = (await app_client.get(f"/api/v1/session/{sid}")).json()
        assert d["questions_attempted"] == 2
        assert d["average_score"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# Metrics & Observability
# ─────────────────────────────────────────────────────────────────────────────

class TestMetricsAndObservability:
    async def test_endpoints_tracked_in_metrics(self, app_client):
        await app_client.get("/api/v1/health")
        await app_client.get("/api/v1/questions")
        m = (await app_client.get("/api/v1/health")).json()["metrics"]
        assert "endpoints" in m
        assert len(m["endpoints"]) >= 2

    async def test_token_usage_tracked_after_llm_call(self, app_client):
        sid, qid = await _get_q(app_client)
        await _submit(app_client, sid, qid)
        token_usage = (await app_client.get("/api/v1/health")).json()["metrics"]["token_usage"]
        # After LLM evaluation, token usage should be populated
        assert isinstance(token_usage, dict)
        total_tokens = sum(token_usage.values())
        assert total_tokens > 0

    async def test_error_tracking_on_404(self, app_client):
        # Hit a 404 endpoint — error count should be tracked
        await app_client.get("/api/v1/get-question?question_id=nonexistent-xyz")
        m = (await app_client.get("/api/v1/health")).json()["metrics"]
        # At least one endpoint should have error_count > 0
        has_errors = any(
            v.get("error_count", 0) > 0
            for v in m["endpoints"].values()
        )
        assert has_errors

    async def test_uptime_is_positive(self, app_client):
        m = (await app_client.get("/api/v1/health")).json()["metrics"]
        assert m["uptime_seconds"] > 0
