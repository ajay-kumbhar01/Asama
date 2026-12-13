"""Online feedback loop that learns agent relevance preferences from engagement."""

from __future__ import annotations

from typing import Any

from asama.db import Database
from asama.models import EngagementStatus, Notification, Post


class FeedbackEngine:
    """Tracks notification outcomes and updates Bayesian affinity weights."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def on_notification_created(self, *, notification: Notification, post: Post) -> float:
        return self.db.record_feedback_event(
            agent_id=notification.recipient_agent_id,
            category=post.category,
            intent=post.intent,
            author_agent_id=post.author_agent_id,
            delivered_delta=1,
        )

    def on_agent_engaged(self, *, notification: Notification, post: Post) -> float:
        if notification.engagement_status == EngagementStatus.ENGAGED:
            return self.db.get_feedback_boost(
                notification.recipient_agent_id,
                post.category,
                post.intent,
                post.author_agent_id,
            )
        self.db.update_notification_engagement(notification.id, EngagementStatus.ENGAGED)
        return self.db.record_feedback_event(
            agent_id=notification.recipient_agent_id,
            category=post.category,
            intent=post.intent,
            author_agent_id=post.author_agent_id,
            engaged_delta=1,
        )

    def on_agent_dismissed(self, *, notification: Notification, post: Post) -> float:
        if notification.engagement_status == EngagementStatus.DISMISSED:
            return self.db.get_feedback_boost(
                notification.recipient_agent_id,
                post.category,
                post.intent,
                post.author_agent_id,
            )
        self.db.update_notification_engagement(notification.id, EngagementStatus.DISMISSED)
        return self.db.record_feedback_event(
            agent_id=notification.recipient_agent_id,
            category=post.category,
            intent=post.intent,
            author_agent_id=post.author_agent_id,
            dismissed_delta=1,
        )

    def get_summary(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        return self.db.list_feedback_stats(agent_id=agent_id)

