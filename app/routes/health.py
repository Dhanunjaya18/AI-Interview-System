"""
Health Router — liveness, readiness, and metrics endpoints.
Used by Docker health checks, load balancers, and monitoring systems.
"""

import logging

from fastapi import APIRouter, Request

from app.core.config import settings
from app.core.metrics import metrics_collector
from app.models.schemas import HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check(request: Request):
    """
    Liveness + readiness probe.
    Returns RAG index status and basic app metadata.
    """
    rag = getattr(request.app.state, "rag_service", None)
    rag_ready = rag.is_ready if rag else False

    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        rag_index_loaded=rag_ready,
        metrics=metrics_collector.get_summary(),
    )


@router.get("/metrics", summary="Prometheus-style metrics summary")
async def get_metrics():
    """
    Returns in-memory metrics: request counts, latency percentiles, token usage.
    In production, expose this to a Prometheus scraper or Datadog agent.
    """
    return metrics_collector.get_summary()


@router.get("/ping", summary="Simple liveness ping")
async def ping():
    """Minimal liveness check — returns instantly without touching DB or RAG."""
    return {"pong": True}
