# 🧠 AI System Design Interviewer

> A production-grade, agentic RAG system that conducts real system design interviews — evaluates answers using LLM + FAISS vector search, and returns structured multi-dimensional feedback.

---

## 📐 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      Client (curl / UI)                       │
└────────────────────────────┬────────────────────────────────┘
                             │ HTTP
┌────────────────────────────▼────────────────────────────────┐
│                    FastAPI Application                        │
│  ┌─────────────┐  ┌──────────────────┐  ┌────────────────┐  │
│  │ Request     │  │ Interview Router  │  │ Health Router  │  │
│  │ Middleware  │  │ /get-question     │  │ /health        │  │
│  │ (metrics,   │  │ /submit-answer    │  │ /ready         │  │
│  │  request ID)│  │ /feedback         │  │                │  │
│  └─────────────┘  └────────┬─────────┘  └────────────────┘  │
└───────────────────────────┬─────────────────────────────────┘
                             │
┌───────────────────────────▼─────────────────────────────────┐
│                   Agent Orchestrator                          │
│  ┌──────────────────┐  ┌─────────────┐  ┌────────────────┐  │
│  │ InterviewerAgent │  │EvaluatorAgent│  │  FeedbackAgent │  │
│  │                  │  │             │  │                │  │
│  │ Selects/presents │  │Scores answer│  │Generates recs  │  │
│  │ questions        │  │by dimension │  │& follow-ups    │  │
│  └────────┬─────────┘  └──────┬──────┘  └───────┬────────┘  │
│           │                   │                  │            │
│     ┌─────▼──────┐    ┌───────▼────────┐         │            │
│     │  Question  │    │  Evaluation    │         │            │
│     │  Loader    │    │  Service       │         │            │
│     │ (JSON file)│    │(LLM + RAG call)│         │            │
│     └────────────┘    └───────┬────────┘         │            │
└───────────────────────────────┼──────────────────┘            │
                                │                               │
              ┌─────────────────┼───────────────────────────────┘
              │                 │
┌─────────────▼──┐  ┌───────────▼──────┐  ┌────────────────────┐
│  LLM Service   │  │   RAG Service    │  │   SQLite Database  │
│  (OpenAI API)  │  │   (FAISS index)  │  │  (Sessions/Rounds) │
│                │  │                  │  │                    │
│ - gpt-4o-mini  │  │ - text embeddings│  │ - InterviewSession │
│ - retry logic  │  │ - FAISS flat L2  │  │ - InterviewRound   │
│ - token track  │  │ - top-K retrieval│  │                    │
└────────────────┘  └──────────────────┘  └────────────────────┘
```

### Multi-Agent Design

| Agent | Role | Inputs | Outputs |
|-------|------|--------|---------|
| **InterviewerAgent** | Question selection & presentation | difficulty, question_id | `Question` object |
| **EvaluatorAgent** | Answer scoring via RAG + LLM | question, answer | `EvaluationResult` with per-dimension scores |
| **FeedbackAgent** | Actionable improvement suggestions | question, answer, evaluation | `FeedbackResponse` with suggestions, follow-ups |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- OpenAI API key (`sk-...`)

### 1. Clone and Install

```bash
git clone <repo-url>
cd ai-interview-system

# Create virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

### 3. Start the Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

On first startup, the system will:
1. Create the SQLite database
2. Read knowledge base `.txt` files from `data/knowledge_base/`
3. Embed all chunks via OpenAI Embeddings API (~30-60 seconds)
4. Save the FAISS index to `data/faiss_index` (cached for subsequent starts)

Subsequent starts load the cached index in ~1 second.

---

## 🐳 Docker Setup

```bash
# Build and run
docker compose up --build

# Or with Docker directly
docker build -t ai-interviewer .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=sk-your-key \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/logs:/app/logs \
  ai-interviewer
```

---

## 📡 API Reference

### Interactive Docs
Once running, visit: **http://localhost:8000/docs**

---

### `GET /api/v1/get-question`

Start or continue an interview session by getting a system design question.

**Query Parameters:**
| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `difficulty` | `easy\|medium\|hard` | No | Filter by difficulty |
| `question_id` | string | No | Request a specific question (e.g., `sd-001`) |
| `session_id` | string | No | Resume an existing session |

**Example:**
```bash
curl http://localhost:8000/api/v1/get-question
curl http://localhost:8000/api/v1/get-question?difficulty=hard
curl http://localhost:8000/api/v1/get-question?question_id=sd-001
```

**Response:**
```json
{
  "question": {
    "id": "sd-001",
    "title": "Design URL Shortener",
    "description": "Design a URL shortening service like bit.ly...",
    "difficulty": "medium",
    "category": "Web Services",
    "hints": ["Think about the read-to-write ratio (reads >> writes)", "..."],
    "expected_topics": ["hashing strategy (MD5/base62)", "caching with Redis", "..."]
  },
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "question_number": 1,
  "total_questions": 25
}
```

---

### `POST /api/v1/submit-answer`

Submit your answer for AI evaluation.

**Request Body:**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "question_id": "sd-001",
  "answer": "I would design the URL shortener using a base62 encoding scheme. For storage, I'd use a distributed key-value store like DynamoDB for the short-code to long-URL mapping, with Redis as an in-memory cache for the most frequently accessed URLs. The write path would hash the URL, store in DynamoDB, and return the short code. The read path would first check Redis (high hit rate), then fall back to DynamoDB. For scale, I'd add a CDN layer for redirects and use consistent hashing if sharding is needed..."
}
```

**Response:**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "question_id": "sd-001",
  "overall_score": 7.8,
  "grade": "B+",
  "dimension_scores": [
    {
      "dimension": "Scalability",
      "score": 8.0,
      "comment": "Good horizontal scaling plan with CDN integration."
    },
    {
      "dimension": "Database Design",
      "score": 8.5,
      "comment": "Excellent choice of DynamoDB + Redis combination with clear rationale."
    },
    {
      "dimension": "API Design",
      "score": 7.0,
      "comment": "Covered the redirect flow but didn't mention API versioning or rate limiting."
    },
    {
      "dimension": "Caching Strategy",
      "score": 8.0,
      "comment": "Redis cache-aside pattern correctly identified with cache warming consideration."
    },
    {
      "dimension": "Fault Tolerance",
      "score": 7.5,
      "comment": "Mentioned replication but circuit breakers and graceful degradation not addressed."
    }
  ],
  "strengths": [
    "Excellent DynamoDB + Redis combination with clear architectural rationale",
    "CDN integration for redirect acceleration shows advanced thinking"
  ],
  "weaknesses": [
    "Did not address rate limiting to prevent abuse",
    "Analytics pipeline for click tracking not discussed"
  ],
  "suggestions": [
    "Add rate limiting per IP at the API gateway to prevent abuse.",
    "Discuss the analytics pipeline: how would you track click counts at scale?",
    "Address the write path more: how do you handle hash collisions?"
  ],
  "ideal_answer_summary": "An ideal answer covers base62 hashing with collision handling, DynamoDB for persistence, Redis for hot-URL caching, CDN for redirects, rate limiting, and a separate analytics pipeline using a time-series database.",
  "follow_up_questions": [
    "How would you handle a scenario where 90% of traffic goes to 1% of URLs (hot keys)?",
    "What happens if the Redis cache is lost? How do you avoid a thundering herd on DynamoDB?"
  ],
  "evaluation_latency_ms": 2340.5,
  "token_usage": {}
}
```

---

### `GET /api/v1/feedback/{session_id}`

Retrieve the latest feedback for a session (useful for async polling).

```bash
curl http://localhost:8000/api/v1/feedback/550e8400-e29b-41d4-a716-446655440000
```

---

### `GET /api/v1/session/{session_id}`

Get a session summary with average score across all attempted questions.

```bash
curl http://localhost:8000/api/v1/session/550e8400-e29b-41d4-a716-446655440000
```

**Response:**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "in_progress",
  "questions_attempted": 3,
  "average_score": 7.3,
  "created_at": "2024-12-01T10:30:00Z",
  "completed_at": null
}
```

---

### `GET /api/v1/health`

Health check with runtime metrics.

```bash
curl http://localhost:8000/api/v1/health
```

---

## 🧪 Running Tests

```bash
# Run all tests (no API key needed — all external calls are mocked)
pytest tests/ -v

# Run with coverage
pip install pytest-cov
pytest tests/ --cov=app --cov-report=term-missing
```

---

## 📁 Project Structure

```
ai-interview-system/
├── app/
│   ├── main.py                    # FastAPI app factory + middleware
│   ├── core/
│   │   ├── config.py              # Pydantic-settings configuration
│   │   ├── database.py            # Async SQLAlchemy engine + session
│   │   ├── exceptions.py          # Domain-specific exception classes
│   │   ├── logging_config.py      # Structured logging setup
│   │   └── metrics.py             # In-memory metrics collector
│   ├── models/
│   │   ├── schemas.py             # Pydantic v2 request/response schemas
│   │   └── orm_models.py          # SQLAlchemy ORM models
│   ├── routes/
│   │   ├── interview.py           # Core interview API endpoints
│   │   └── health.py              # Health + readiness probes
│   ├── services/
│   │   ├── llm_service.py         # OpenAI wrapper with retry logic
│   │   ├── rag_service.py         # FAISS vector store + retrieval
│   │   ├── evaluation_service.py  # Multi-dimensional scoring engine
│   │   └── agent_service.py       # InterviewerAgent, EvaluatorAgent, FeedbackAgent
│   └── utils/
│       └── question_loader.py     # JSON question bank loader
│
├── data/
│   ├── questions.json             # 25 system design questions
│   └── knowledge_base/            # RAG knowledge base (.txt files)
│       ├── scalability.txt
│       ├── databases.txt
│       ├── api_design.txt
│       ├── caching.txt
│       ├── fault_tolerance.txt
│       └── design_patterns.txt
│
├── tests/
│   └── test_api.py                # Full integration test suite (mocked LLM/FAISS)
│
├── logs/                          # Rotating log files (auto-created)
├── Dockerfile                     # Multi-stage production Docker build
├── docker-compose.yml             # One-command local deployment
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── pytest.ini                     # Test configuration
└── README.md
```

---

## ⚙️ Configuration Reference

All configuration is managed via environment variables (`.env` file).

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *required* | Your OpenAI API key |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat completion model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `RAG_TOP_K` | `5` | Number of context chunks to retrieve |
| `RAG_CHUNK_SIZE` | `800` | Characters per knowledge base chunk |
| `DATABASE_URL` | SQLite | Database connection string |
| `MIN_ANSWER_LENGTH` | `50` | Minimum answer characters to evaluate |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## 🔧 Extending the System

### Add More Questions
Edit `data/questions.json`. Each question requires: `id`, `title`, `description`, `difficulty`, `category`, `hints`, `expected_topics`.

### Add Knowledge Base Documents
Drop `.txt` files into `data/knowledge_base/`. Delete `data/faiss_index` to force a rebuild on next startup.

### Change the LLM Model
Update `OPENAI_CHAT_MODEL=gpt-4o` in `.env` for higher quality evaluations.

### Swap to PostgreSQL
```
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/interviews_db
```
Install: `pip install asyncpg`

---

## 📊 Evaluation Scoring Rubric

Each answer is scored across 5 dimensions:

| Dimension | Weight | What's Evaluated |
|-----------|--------|-----------------|
| **Scalability** | 25% | Horizontal scaling, load balancing, stateless design, auto-scaling |
| **Database Design** | 20% | DB type selection, schema, indexing, sharding |
| **Caching Strategy** | 20% | Cache layer selection, eviction policy, invalidation strategy |
| **Fault Tolerance** | 20% | Replication, circuit breakers, retry logic, graceful degradation |
| **API Design** | 15% | REST conventions, versioning, pagination, error handling |

**Grade scale:** A+ (≥9.0), A (≥8.5), A- (≥8.0), B+ (≥7.5), B (≥7.0), B- (≥6.5), C+ (≥6.0), C (≥5.5), C- (≥5.0), D (<5.0)
