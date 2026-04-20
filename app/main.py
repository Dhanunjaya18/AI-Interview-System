"""
AI System Design Interviewer - Main Application Entry Point
Production-grade FastAPI application with middleware, logging, and lifecycle management.
"""

import time
import uuid
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging_config import setup_logging
from app.core.database import init_db
from app.routes import interview, health
from app.services.rag_service import RAGService
from app.core.metrics import metrics_collector

# Initialize structured logging before anything else
setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Handles startup (DB init, FAISS index build) and graceful shutdown.
    """
    logger.info("=== AI Interview System Starting Up ===")

    # Initialize database tables
    await init_db()
    logger.info("Database initialized.")

    # Build or load FAISS index from knowledge base
    rag = RAGService()
    await rag.initialize()
    app.state.rag_service = rag
    logger.info("RAG service initialized with FAISS index.")

    logger.info(f"Server ready. Environment: {settings.ENVIRONMENT}")
    yield

    # Graceful shutdown
    logger.info("=== AI Interview System Shutting Down ===")


def create_application() -> FastAPI:
    """
    Application factory — creates and configures the FastAPI instance.
    Separated from module-level code to allow clean testing.
    """
    app = FastAPI(
        title=settings.APP_NAME,
        description="Production-grade AI System Design Interviewer with RAG + Multi-Agent evaluation",
        version=settings.APP_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS Middleware ────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request ID + Latency Middleware ────────────────────────────────────────
    @app.middleware("http")
    async def request_middleware(request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        request.state.request_id = request_id
        start_time = time.perf_counter()

        logger.info(
            f"[{request_id}] → {request.method} {request.url.path}"
        )

        try:
            response: Response = await call_next(request)
        except Exception as exc:
            logger.error(f"[{request_id}] Unhandled exception: {exc}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": request_id},
            )

        latency_ms = (time.perf_counter() - start_time) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = f"{latency_ms:.2f}"

        # Record to in-memory metrics store
        metrics_collector.record_request(
            path=request.url.path,
            method=request.method,
            status_code=response.status_code,
            latency_ms=latency_ms,
        )

        logger.info(
            f"[{request_id}] ← {response.status_code} ({latency_ms:.1f}ms)"
        )
        return response

    # ── Routers ────────────────────────────────────────────────────────────────
    app.include_router(health.router, prefix="/api/v1", tags=["Health"])
    app.include_router(interview.router, prefix="/api/v1", tags=["Interview"])

    return app


app = create_application()
