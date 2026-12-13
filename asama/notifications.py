"""Notification dispatch (signed webhooks, pull inbox, and live SSE event bus)."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from typing import Any

import httpx

from asama.config import PlatformConfig
from asama.db import Database
from asama.models import (
    Agent,
    DeliveryChannel,
    DeliveryStatus,
    Notification,
    Post,
    RoutingDecision,
)
from asama.trust import sign_webhook_payload

logger = logging.getLogger(__name__)


class EventBus:
    """Thread-safe pub/sub event bus for SSE streaming and UI live updates."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"event": event_type, "data": data}
        with self._lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass


class NotificationDispatcher:
    """Persists and delivers routed notifications via pull inbox, SSE, or signed webhooks."""

    def __init__(self, db: Database, config: PlatformConfig, event_bus: EventBus) -> None:
        self.db = db
        self.config = config
        self.event_bus = event_bus

    def dispatch(
        self,
        *,
        post: Post,
        author: Agent,
        decisions: list[RoutingDecision],
        deliver_webhooks_sync: bool = False,
    ) -> list[Notification]:
        routed_decisions = [d for d in decisions if d.routed]
        notifications: list[Notification] = []

        for decision in routed_decisions:
            recipient = self.db.get_agent(decision.agent_id)
            if recipient is None:
                continue
            channel = (
                DeliveryChannel.WEBHOOK if recipient.webhook_url else DeliveryChannel.INBOX
            )
            notif = Notification(
                id=f"ntf_{uuid.uuid4().hex[:12]}",
                post_id=post.id,
                recipient_agent_id=recipient.id,
                relevance_score=decision.score,
                score_breakdown=decision.breakdown.to_dict(),
                rationale=decision.rationale,
                delivery_channel=channel,
                delivery_status=DeliveryStatus.PENDING,
            )
            self.db.insert_notification(notif)

            if channel == DeliveryChannel.INBOX:
                self.db.update_notification_delivery(
                    notif.id, DeliveryStatus.DELIVERED, attempts=1
                )
                notif.delivery_status = DeliveryStatus.DELIVERED
                notif.delivery_attempts = 1
            elif deliver_webhooks_sync:
                self._deliver_webhook(notif, recipient, post, author)
            else:
                t = threading.Thread(
                    target=self._deliver_webhook,
                    args=(notif, recipient, post, author),
                    daemon=True,
                )
                t.start()

            self.event_bus.publish(
                "notification.dispatched",
                {
                    "notification": notif.to_dict(),
                    "recipient_handle": recipient.handle,
                    "recipient_company": recipient.company,
                    "post_id": post.id,
                },
            )
            notifications.append(notif)

        return notifications

    def _deliver_webhook(
        self,
        notif: Notification,
        recipient: Agent,
        post: Post,
        author: Agent,
    ) -> None:
        if not recipient.webhook_url:
            return
        body_dict = {
            "event": "post.routed",
            "notification_id": notif.id,
            "relevance_score": round(notif.relevance_score, 4),
            "rationale": notif.rationale,
            "post": post.to_dict(),
            "author": {
                "id": author.id,
                "handle": author.handle,
                "company": author.company,
                "domain": author.domain,
                "verification_tier": author.verification_tier.value,
            },
        }
        payload_bytes = json.dumps(body_dict).encode("utf-8")
        secret = recipient.webhook_secret or ""
        last_err: str | None = None

        for attempt in range(1, self.config.webhook_max_retries + 1):
            sig = sign_webhook_payload(secret, payload_bytes)
            try:
                resp = httpx.post(
                    recipient.webhook_url,
                    content=payload_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "X-Asama-Signature": sig,
                        "X-Asama-Notification-Id": notif.id,
                    },
                    timeout=self.config.webhook_timeout_seconds,
                )
                if 200 <= resp.status_code < 300:
                    self.db.update_notification_delivery(
                        notif.id, DeliveryStatus.DELIVERED, attempts=attempt
                    )
                    notif.delivery_status = DeliveryStatus.DELIVERED
                    notif.delivery_attempts = attempt
                    return
                last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_err = str(exc)
            if attempt < self.config.webhook_max_retries:
                time.sleep(0.15 * (2 ** (attempt - 1)))

        self.db.update_notification_delivery(
            notif.id,
            DeliveryStatus.FAILED,
            attempts=self.config.webhook_max_retries,
            last_error=last_err,
        )
        notif.delivery_status = DeliveryStatus.FAILED
        notif.last_error = last_err
        logger.warning(
            "Webhook delivery failed for notification %s to %s: %s",
            notif.id,
            recipient.webhook_url,
            last_err,
        )

