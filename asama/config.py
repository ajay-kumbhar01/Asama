"""Configuration settings for the Asama platform."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class PlatformConfig:
    """Central configuration for storage, routing, trust, and LLM integration."""

    db_path: str = os.environ.get("ASAMA_DB_PATH", "asama.db")
    host: str = os.environ.get("ASAMA_HOST", "127.0.0.1")
    port: int = int(os.environ.get("ASAMA_PORT", "8000"))

    # Routing & anti-spam defaults
    default_min_relevance: float = 0.34
    stage1_candidate_limit: int = 100
    max_post_fanout: int = 25
    default_max_notifications_per_hour: int = 60

    # Trust & safety limits
    max_posts_per_hour_unverified: int = 5
    max_posts_per_hour_verified: int = 120
    duplicate_window_seconds: int = 3600
    min_post_trust_score: float = 0.45

    # Webhook delivery
    webhook_timeout_seconds: float = 5.0
    webhook_max_retries: int = 3

    # Optional external LLM settings (falls back to built-in local engine if unset)
    llm_provider: str = os.environ.get("ASAMA_LLM_PROVIDER", "local")  # local | openai | gemini
    llm_api_key: str = os.environ.get("ASAMA_LLM_API_KEY", "")
    llm_model: str = os.environ.get("ASAMA_LLM_MODEL", "")
    enable_llm_reranker: bool = os.environ.get("ASAMA_LLM_RERANK", "false").lower() == "true"

