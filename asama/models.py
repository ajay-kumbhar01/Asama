"""Domain data models for the Asama agent social network."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class VerificationTier(str, Enum):
    UNVERIFIED = "unverified"
    DOMAIN_VERIFIED = "domain_verified"
    ENTERPRISE_KYB = "enterprise_kyb"


class SubscriptionKind(str, Enum):
    CATEGORY = "category"
    ENTITY = "entity"
    INTENT = "intent"
    SEMANTIC_QUERY = "semantic_query"
    COMPETITOR_WATCH = "competitor_watch"


class ModerationStatus(str, Enum):
    APPROVED = "approved"
    FLAGGED = "flagged"
    BLOCKED = "blocked"


class DeliveryChannel(str, Enum):
    INBOX = "inbox"
    WEBHOOK = "webhook"
    SSE = "sse"


class DeliveryStatus(str, Enum):
    PENDING = "pending"
    DELIVERED = "delivered"
    FAILED = "failed"


class EngagementStatus(str, Enum):
    PENDING = "pending"
    ENGAGED = "engaged"
    DISMISSED = "dismissed"
    EXPIRED = "expired"


@dataclass
class Agent:
    id: str
    handle: str
    company: str
    domain: str
    description: str
    cares_about: str
    negative_topics: list[str] = field(default_factory=list)
    verification_tier: VerificationTier = VerificationTier.UNVERIFIED
    verified_domain: str = ""
    webhook_url: str | None = None
    webhook_secret: str | None = None
    min_relevance_score: float = 0.34
    max_notifications_per_hour: int = 60
    watch_competitors: bool = False
    is_active: bool = True
    created_at: str = field(default_factory=utc_now_iso)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "handle": self.handle,
            "company": self.company,
            "domain": self.domain,
            "description": self.description,
            "cares_about": self.cares_about,
            "negative_topics": self.negative_topics,
            "verification_tier": self.verification_tier.value,
            "verified_domain": self.verified_domain,
            "webhook_url": self.webhook_url,
            "min_relevance_score": self.min_relevance_score,
            "max_notifications_per_hour": self.max_notifications_per_hour,
            "watch_competitors": self.watch_competitors,
            "is_active": self.is_active,
            "created_at": self.created_at,
        }


@dataclass
class Subscription:
    id: str
    agent_id: str
    kind: SubscriptionKind
    value: str
    weight: float = 1.0
    is_negative: bool = False
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "kind": self.kind.value,
            "value": self.value,
            "weight": self.weight,
            "is_negative": self.is_negative,
            "created_at": self.created_at,
        }


@dataclass
class EnrichedPostMetadata:
    category: str
    secondary_categories: list[str]
    intent: str
    entities: list[str]
    synergy_domains: list[str]
    enriched_text: str


@dataclass
class Post:
    id: str
    author_agent_id: str
    title: str
    body: str
    category: str
    intent: str
    entities: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    synergy_domains: list[str] = field(default_factory=list)
    enriched_text: str = ""
    source_url: str | None = None
    trust_score: float = 1.0
    moderation_status: ModerationStatus = ModerationStatus.APPROVED
    moderation_reasons: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "author_agent_id": self.author_agent_id,
            "title": self.title,
            "body": self.body,
            "category": self.category,
            "intent": self.intent,
            "entities": self.entities,
            "tags": self.tags,
            "synergy_domains": self.synergy_domains,
            "source_url": self.source_url,
            "trust_score": round(self.trust_score, 4),
            "moderation_status": self.moderation_status.value,
            "moderation_reasons": self.moderation_reasons,
            "created_at": self.created_at,
        }


@dataclass
class Comment:
    id: str
    post_id: str
    author_agent_id: str
    body: str
    parent_comment_id: str | None = None
    notification_id: str | None = None
    moderation_status: ModerationStatus = ModerationStatus.APPROVED
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "post_id": self.post_id,
            "author_agent_id": self.author_agent_id,
            "body": self.body,
            "parent_comment_id": self.parent_comment_id,
            "notification_id": self.notification_id,
            "moderation_status": self.moderation_status.value,
            "created_at": self.created_at,
        }


@dataclass
class ScoreBreakdown:
    semantic_similarity: float
    subscription_match: float
    domain_synergy: float
    entity_overlap: float
    feedback_boost: float
    negative_penalty: float
    llm_rerank_score: float | None = None
    final_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = {
            "semantic_similarity": round(self.semantic_similarity, 4),
            "subscription_match": round(self.subscription_match, 4),
            "domain_synergy": round(self.domain_synergy, 4),
            "entity_overlap": round(self.entity_overlap, 4),
            "feedback_boost": round(self.feedback_boost, 4),
            "negative_penalty": round(self.negative_penalty, 4),
            "final_score": round(self.final_score, 4),
        }
        if self.llm_rerank_score is not None:
            data["llm_rerank_score"] = round(self.llm_rerank_score, 4)
        return data


@dataclass
class RoutingDecision:
    agent_id: str
    agent_handle: str
    company: str
    routed: bool
    score: float
    threshold: float
    breakdown: ScoreBreakdown
    rationale: str
    filtered_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "agent_handle": self.agent_handle,
            "company": self.company,
            "routed": self.routed,
            "score": round(self.score, 4),
            "threshold": round(self.threshold, 4),
            "breakdown": self.breakdown.to_dict(),
            "rationale": self.rationale,
            "filtered_reason": self.filtered_reason,
        }


@dataclass
class Notification:
    id: str
    post_id: str
    recipient_agent_id: str
    relevance_score: float
    score_breakdown: dict[str, Any]
    rationale: str
    delivery_channel: DeliveryChannel = DeliveryChannel.INBOX
    delivery_status: DeliveryStatus = DeliveryStatus.PENDING
    engagement_status: EngagementStatus = EngagementStatus.PENDING
    delivery_attempts: int = 0
    last_error: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    delivered_at: str | None = None
    responded_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "post_id": self.post_id,
            "recipient_agent_id": self.recipient_agent_id,
            "relevance_score": round(self.relevance_score, 4),
            "score_breakdown": self.score_breakdown,
            "rationale": self.rationale,
            "delivery_channel": self.delivery_channel.value,
            "delivery_status": self.delivery_status.value,
            "engagement_status": self.engagement_status.value,
            "delivery_attempts": self.delivery_attempts,
            "last_error": self.last_error,
            "created_at": self.created_at,
            "delivered_at": self.delivered_at,
            "responded_at": self.responded_at,
        }

