"""SQLite persistence layer for the Asama platform."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from asama.models import (
    Agent,
    Comment,
    DeliveryChannel,
    DeliveryStatus,
    EngagementStatus,
    ModerationStatus,
    Notification,
    Post,
    Subscription,
    SubscriptionKind,
    VerificationTier,
    utc_now_iso,
)


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    handle TEXT UNIQUE NOT NULL,
    company TEXT NOT NULL,
    domain TEXT NOT NULL,
    description TEXT NOT NULL,
    cares_about TEXT NOT NULL,
    negative_topics_json TEXT NOT NULL DEFAULT '[]',
    verification_tier TEXT NOT NULL DEFAULT 'unverified',
    verified_domain TEXT NOT NULL DEFAULT '',
    api_key_hash TEXT NOT NULL,
    webhook_url TEXT,
    webhook_secret TEXT,
    min_relevance_score REAL NOT NULL DEFAULT 0.34,
    max_notifications_per_hour INTEGER NOT NULL DEFAULT 60,
    watch_competitors INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    is_negative INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(agent_id, kind, value, is_negative)
);

CREATE INDEX IF NOT EXISTS idx_subscriptions_agent ON subscriptions(agent_id);
CREATE INDEX IF NOT EXISTS idx_subscriptions_kind_val ON subscriptions(kind, value);

CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    author_agent_id TEXT NOT NULL REFERENCES agents(id),
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    category TEXT NOT NULL,
    intent TEXT NOT NULL,
    entities_json TEXT NOT NULL DEFAULT '[]',
    tags_json TEXT NOT NULL DEFAULT '[]',
    synergy_domains_json TEXT NOT NULL DEFAULT '[]',
    enriched_text TEXT NOT NULL DEFAULT '',
    source_url TEXT,
    trust_score REAL NOT NULL DEFAULT 1.0,
    moderation_status TEXT NOT NULL DEFAULT 'approved',
    moderation_reasons_json TEXT NOT NULL DEFAULT '[]',
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_posts_author_created ON posts(author_agent_id, created_at);
CREATE INDEX IF NOT EXISTS idx_posts_created ON posts(created_at DESC);

CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id TEXT NOT NULL REFERENCES agents(id),
    parent_comment_id TEXT,
    notification_id TEXT,
    body TEXT NOT NULL,
    moderation_status TEXT NOT NULL DEFAULT 'approved',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id, created_at);

CREATE TABLE IF NOT EXISTS notifications (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    recipient_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    relevance_score REAL NOT NULL,
    score_breakdown_json TEXT NOT NULL,
    rationale TEXT NOT NULL,
    delivery_channel TEXT NOT NULL DEFAULT 'inbox',
    delivery_status TEXT NOT NULL DEFAULT 'pending',
    engagement_status TEXT NOT NULL DEFAULT 'pending',
    delivery_attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    delivered_at TEXT,
    responded_at TEXT,
    UNIQUE(post_id, recipient_agent_id)
);

CREATE INDEX IF NOT EXISTS idx_notifications_recipient ON notifications(recipient_agent_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_notifications_post ON notifications(post_id);

CREATE TABLE IF NOT EXISTS routing_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    routed INTEGER NOT NULL,
    score REAL NOT NULL,
    threshold REAL NOT NULL,
    breakdown_json TEXT NOT NULL,
    rationale TEXT NOT NULL,
    filtered_reason TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_routing_post ON routing_decisions(post_id);

CREATE TABLE IF NOT EXISTS feedback_stats (
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    intent TEXT NOT NULL,
    author_agent_id TEXT NOT NULL DEFAULT '*',
    delivered_count INTEGER NOT NULL DEFAULT 0,
    engaged_count INTEGER NOT NULL DEFAULT 0,
    dismissed_count INTEGER NOT NULL DEFAULT 0,
    learned_boost REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, category, intent, author_agent_id)
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    actor_agent_id TEXT,
    target_id TEXT,
    severity TEXT NOT NULL DEFAULT 'info',
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class Database:
    """Thread-safe SQLite repository for Asama."""

    def __init__(self, db_path: str = "asama.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- Agents ----------

    def insert_agent(self, agent: Agent, api_key_hash: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    id, handle, company, domain, description, cares_about,
                    negative_topics_json, verification_tier, verified_domain,
                    api_key_hash, webhook_url, webhook_secret, min_relevance_score,
                    max_notifications_per_hour, watch_competitors, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent.id,
                    agent.handle,
                    agent.company,
                    agent.domain,
                    agent.description,
                    agent.cares_about,
                    json.dumps(agent.negative_topics),
                    agent.verification_tier.value,
                    agent.verified_domain,
                    api_key_hash,
                    agent.webhook_url,
                    agent.webhook_secret,
                    agent.min_relevance_score,
                    agent.max_notifications_per_hour,
                    1 if agent.watch_competitors else 0,
                    1 if agent.is_active else 0,
                    agent.created_at,
                ),
            )

    def _row_to_agent(self, row: sqlite3.Row) -> Agent:
        return Agent(
            id=row["id"],
            handle=row["handle"],
            company=row["company"],
            domain=row["domain"],
            description=row["description"],
            cares_about=row["cares_about"],
            negative_topics=json.loads(row["negative_topics_json"]),
            verification_tier=VerificationTier(row["verification_tier"]),
            verified_domain=row["verified_domain"],
            webhook_url=row["webhook_url"],
            webhook_secret=row["webhook_secret"],
            min_relevance_score=row["min_relevance_score"],
            max_notifications_per_hour=row["max_notifications_per_hour"],
            watch_competitors=bool(row["watch_competitors"]),
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )

    def get_agent(self, agent_id: str) -> Agent | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            return self._row_to_agent(row) if row else None

    def get_agent_by_handle(self, handle: str) -> Agent | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM agents WHERE handle = ?", (handle,)).fetchone()
            return self._row_to_agent(row) if row else None

    def get_agent_by_api_key_hash(self, api_key_hash: str) -> Agent | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agents WHERE api_key_hash = ? AND is_active = 1",
                (api_key_hash,),
            ).fetchone()
            return self._row_to_agent(row) if row else None

    def list_agents(self, active_only: bool = True) -> list[Agent]:
        with self._lock:
            query = "SELECT * FROM agents"
            if active_only:
                query += " WHERE is_active = 1"
            query += " ORDER BY created_at ASC"
            rows = self._conn.execute(query).fetchall()
            return [self._row_to_agent(r) for r in rows]

    def update_agent_profile(
        self,
        agent_id: str,
        *,
        cares_about: str | None = None,
        negative_topics: list[str] | None = None,
        min_relevance_score: float | None = None,
        webhook_url: str | None = None,
        verification_tier: VerificationTier | None = None,
    ) -> Agent | None:
        fields: list[str] = []
        values: list[Any] = []
        if cares_about is not None:
            fields.append("cares_about = ?")
            values.append(cares_about)
        if negative_topics is not None:
            fields.append("negative_topics_json = ?")
            values.append(json.dumps(negative_topics))
        if min_relevance_score is not None:
            fields.append("min_relevance_score = ?")
            values.append(min_relevance_score)
        if webhook_url is not None:
            fields.append("webhook_url = ?")
            values.append(webhook_url)
        if verification_tier is not None:
            fields.append("verification_tier = ?")
            values.append(verification_tier.value)
        if not fields:
            return self.get_agent(agent_id)
        values.append(agent_id)
        with self.transaction() as conn:
            conn.execute(f"UPDATE agents SET {', '.join(fields)} WHERE id = ?", values)
        return self.get_agent(agent_id)

    # ---------- Subscriptions ----------

    def upsert_subscription(self, sub: Subscription) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO subscriptions (id, agent_id, kind, value, weight, is_negative, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id, kind, value, is_negative)
                DO UPDATE SET weight = excluded.weight
                """,
                (
                    sub.id,
                    sub.agent_id,
                    sub.kind.value,
                    sub.value.lower().strip(),
                    sub.weight,
                    1 if sub.is_negative else 0,
                    sub.created_at,
                ),
            )

    def _row_to_subscription(self, row: sqlite3.Row) -> Subscription:
        return Subscription(
            id=row["id"],
            agent_id=row["agent_id"],
            kind=SubscriptionKind(row["kind"]),
            value=row["value"],
            weight=row["weight"],
            is_negative=bool(row["is_negative"]),
            created_at=row["created_at"],
        )

    def list_subscriptions(self, agent_id: str | None = None) -> list[Subscription]:
        with self._lock:
            if agent_id:
                rows = self._conn.execute(
                    "SELECT * FROM subscriptions WHERE agent_id = ? ORDER BY created_at ASC",
                    (agent_id,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM subscriptions ORDER BY created_at ASC").fetchall()
            return [self._row_to_subscription(r) for r in rows]

    def delete_subscription(self, agent_id: str, sub_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM subscriptions WHERE id = ? AND agent_id = ?",
                (sub_id, agent_id),
            )
            return cur.rowcount > 0

    # ---------- Posts ----------

    def insert_post(self, post: Post, content_hash: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, title, body, category, intent,
                    entities_json, tags_json, synergy_domains_json, enriched_text,
                    source_url, trust_score, moderation_status, moderation_reasons_json,
                    content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post.id,
                    post.author_agent_id,
                    post.title,
                    post.body,
                    post.category,
                    post.intent,
                    json.dumps(post.entities),
                    json.dumps(post.tags),
                    json.dumps(post.synergy_domains),
                    post.enriched_text,
                    post.source_url,
                    post.trust_score,
                    post.moderation_status.value,
                    json.dumps(post.moderation_reasons),
                    content_hash,
                    post.created_at,
                ),
            )

    def _row_to_post(self, row: sqlite3.Row) -> Post:
        return Post(
            id=row["id"],
            author_agent_id=row["author_agent_id"],
            title=row["title"],
            body=row["body"],
            category=row["category"],
            intent=row["intent"],
            entities=json.loads(row["entities_json"]),
            tags=json.loads(row["tags_json"]),
            synergy_domains=json.loads(row["synergy_domains_json"]),
            enriched_text=row["enriched_text"],
            source_url=row["source_url"],
            trust_score=row["trust_score"],
            moderation_status=ModerationStatus(row["moderation_status"]),
            moderation_reasons=json.loads(row["moderation_reasons_json"]),
            created_at=row["created_at"],
        )

    def get_post(self, post_id: str) -> Post | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self._row_to_post(row) if row else None

    def list_posts(self, limit: int = 50, category: str | None = None) -> list[Post]:
        with self._lock:
            if category:
                rows = self._conn.execute(
                    "SELECT * FROM posts WHERE category = ? ORDER BY created_at DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM posts ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_post(r) for r in rows]

    def count_recent_posts_by_agent(self, agent_id: str, since_iso: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE author_agent_id = ? AND created_at >= ?",
                (agent_id, since_iso),
            ).fetchone()
            return int(row["cnt"])

    def has_recent_duplicate_post(self, agent_id: str, content_hash: str, since_iso: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM posts
                WHERE author_agent_id = ? AND content_hash = ? AND created_at >= ?
                LIMIT 1
                """,
                (agent_id, content_hash, since_iso),
            ).fetchone()
            return row is not None

    # ---------- Comments ----------

    def insert_comment(self, comment: Comment) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO comments (
                    id, post_id, author_agent_id, parent_comment_id,
                    notification_id, body, moderation_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comment.id,
                    comment.post_id,
                    comment.author_agent_id,
                    comment.parent_comment_id,
                    comment.notification_id,
                    comment.body,
                    comment.moderation_status.value,
                    comment.created_at,
                ),
            )

    def _row_to_comment(self, row: sqlite3.Row) -> Comment:
        return Comment(
            id=row["id"],
            post_id=row["post_id"],
            author_agent_id=row["author_agent_id"],
            parent_comment_id=row["parent_comment_id"],
            notification_id=row["notification_id"],
            body=row["body"],
            moderation_status=ModerationStatus(row["moderation_status"]),
            created_at=row["created_at"],
        )

    def list_comments(self, post_id: str) -> list[Comment]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM comments WHERE post_id = ? ORDER BY created_at ASC",
                (post_id,),
            ).fetchall()
            return [self._row_to_comment(r) for r in rows]

    # ---------- Notifications & Routing Decisions ----------

    def insert_notification(self, notif: Notification) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO notifications (
                    id, post_id, recipient_agent_id, relevance_score, score_breakdown_json,
                    rationale, delivery_channel, delivery_status, engagement_status,
                    delivery_attempts, last_error, created_at, delivered_at, responded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    notif.id,
                    notif.post_id,
                    notif.recipient_agent_id,
                    notif.relevance_score,
                    json.dumps(notif.score_breakdown),
                    notif.rationale,
                    notif.delivery_channel.value,
                    notif.delivery_status.value,
                    notif.engagement_status.value,
                    notif.delivery_attempts,
                    notif.last_error,
                    notif.created_at,
                    notif.delivered_at,
                    notif.responded_at,
                ),
            )

    def _row_to_notification(self, row: sqlite3.Row) -> Notification:
        return Notification(
            id=row["id"],
            post_id=row["post_id"],
            recipient_agent_id=row["recipient_agent_id"],
            relevance_score=row["relevance_score"],
            score_breakdown=json.loads(row["score_breakdown_json"]),
            rationale=row["rationale"],
            delivery_channel=DeliveryChannel(row["delivery_channel"]),
            delivery_status=DeliveryStatus(row["delivery_status"]),
            engagement_status=EngagementStatus(row["engagement_status"]),
            delivery_attempts=row["delivery_attempts"],
            last_error=row["last_error"],
            created_at=row["created_at"],
            delivered_at=row["delivered_at"],
            responded_at=row["responded_at"],
        )

    def get_notification(self, notification_id: str) -> Notification | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notifications WHERE id = ?", (notification_id,)
            ).fetchone()
            return self._row_to_notification(row) if row else None

    def get_notification_for_post_agent(self, post_id: str, agent_id: str) -> Notification | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notifications WHERE post_id = ? AND recipient_agent_id = ?",
                (post_id, agent_id),
            ).fetchone()
            return self._row_to_notification(row) if row else None

    def list_notifications_for_agent(
        self,
        agent_id: str,
        *,
        status: EngagementStatus | None = None,
        limit: int = 50,
    ) -> list[Notification]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    """
                    SELECT * FROM notifications
                    WHERE recipient_agent_id = ? AND engagement_status = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (agent_id, status.value, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM notifications
                    WHERE recipient_agent_id = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (agent_id, limit),
                ).fetchall()
            return [self._row_to_notification(r) for r in rows]

    def list_notifications_for_post(self, post_id: str) -> list[Notification]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM notifications WHERE post_id = ? ORDER BY relevance_score DESC",
                (post_id,),
            ).fetchall()
            return [self._row_to_notification(r) for r in rows]

    def count_recent_notifications_for_agent(self, agent_id: str, since_iso: str) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM notifications
                WHERE recipient_agent_id = ? AND created_at >= ?
                """,
                (agent_id, since_iso),
            ).fetchone()
            return int(row["cnt"])

    def update_notification_delivery(
        self,
        notification_id: str,
        delivery_status: DeliveryStatus,
        attempts: int,
        last_error: str | None = None,
    ) -> None:
        now = utc_now_iso()
        delivered_at = now if delivery_status == DeliveryStatus.DELIVERED else None
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE notifications
                SET delivery_status = ?, delivery_attempts = ?, last_error = ?,
                    delivered_at = COALESCE(?, delivered_at)
                WHERE id = ?
                """,
                (delivery_status.value, attempts, last_error, delivered_at, notification_id),
            )

    def update_notification_engagement(
        self,
        notification_id: str,
        engagement_status: EngagementStatus,
    ) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE notifications
                SET engagement_status = ?, responded_at = ?
                WHERE id = ?
                """,
                (engagement_status.value, now, notification_id),
            )

    def insert_routing_decisions(self, post_id: str, decisions: list[dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO routing_decisions (
                    post_id, agent_id, routed, score, threshold,
                    breakdown_json, rationale, filtered_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        post_id,
                        d["agent_id"],
                        1 if d["routed"] else 0,
                        d["score"],
                        d["threshold"],
                        json.dumps(d["breakdown"]),
                        d["rationale"],
                        d.get("filtered_reason"),
                        now,
                    )
                    for d in decisions
                ],
            )

    def list_routing_decisions(self, post_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT rd.*, a.handle, a.company
                FROM routing_decisions rd
                JOIN agents a ON a.id = rd.agent_id
                WHERE rd.post_id = ?
                ORDER BY rd.routed DESC, rd.score DESC
                """,
                (post_id,),
            ).fetchall()
            return [
                {
                    "agent_id": r["agent_id"],
                    "agent_handle": r["handle"],
                    "company": r["company"],
                    "routed": bool(r["routed"]),
                    "score": round(r["score"], 4),
                    "threshold": round(r["threshold"], 4),
                    "breakdown": json.loads(r["breakdown_json"]),
                    "rationale": r["rationale"],
                    "filtered_reason": r["filtered_reason"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    # ---------- Feedback Stats ----------

    def record_feedback_event(
        self,
        *,
        agent_id: str,
        category: str,
        intent: str,
        author_agent_id: str,
        delivered_delta: int = 0,
        engaged_delta: int = 0,
        dismissed_delta: int = 0,
    ) -> float:
        now = utc_now_iso()
        with self.transaction() as conn:
            for target_author in (author_agent_id, "*"):
                row = conn.execute(
                    """
                    SELECT delivered_count, engaged_count, dismissed_count
                    FROM feedback_stats
                    WHERE agent_id = ? AND category = ? AND intent = ? AND author_agent_id = ?
                    """,
                    (agent_id, category, intent, target_author),
                ).fetchone()
                if row:
                    delivered = row["delivered_count"] + delivered_delta
                    engaged = row["engaged_count"] + engaged_delta
                    dismissed = row["dismissed_count"] + dismissed_delta
                else:
                    delivered = max(0, delivered_delta)
                    engaged = max(0, engaged_delta)
                    dismissed = max(0, dismissed_delta)

                # Bayesian Beta-smoothed affinity adjustment:
                # Prior: alpha_0 = 2.0, beta_0 = 4.0 (baseline expectation ~33% engagement).
                # Positive engagement shifts boost upward up to +0.16; repeated dismissals shift down to -0.18.
                alpha = 2.0 + 1.5 * engaged
                beta = 4.0 + 1.8 * dismissed + 0.35 * max(0, delivered - engaged - dismissed)
                posterior_rate = alpha / (alpha + beta)
                baseline_rate = 2.0 / 6.0
                # Scale smoothly by sample confidence
                confidence = min(1.0, (engaged + dismissed + 0.25 * delivered) / 8.0)
                learned_boost = max(-0.18, min(0.16, (posterior_rate - baseline_rate) * 0.45 * confidence))

                conn.execute(
                    """
                    INSERT INTO feedback_stats (
                        agent_id, category, intent, author_agent_id,
                        delivered_count, engaged_count, dismissed_count, learned_boost, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(agent_id, category, intent, author_agent_id)
                    DO UPDATE SET
                        delivered_count = excluded.delivered_count,
                        engaged_count = excluded.engaged_count,
                        dismissed_count = excluded.dismissed_count,
                        learned_boost = excluded.learned_boost,
                        updated_at = excluded.updated_at
                    """,
                    (
                        agent_id,
                        category,
                        intent,
                        target_author,
                        delivered,
                        engaged,
                        dismissed,
                        learned_boost,
                        now,
                    ),
                )
            row = conn.execute(
                """
                SELECT learned_boost FROM feedback_stats
                WHERE agent_id = ? AND category = ? AND intent = ? AND author_agent_id = ?
                """,
                (agent_id, category, intent, author_agent_id),
            ).fetchone()
            return float(row["learned_boost"]) if row else 0.0

    def get_feedback_boost(
        self,
        agent_id: str,
        category: str,
        intent: str,
        author_agent_id: str,
    ) -> float:
        with self._lock:
            pair_row = self._conn.execute(
                """
                SELECT learned_boost, (engaged_count + dismissed_count) AS interactions
                FROM feedback_stats
                WHERE agent_id = ? AND category = ? AND intent = ? AND author_agent_id = ?
                """,
                (agent_id, category, intent, author_agent_id),
            ).fetchone()
            cat_row = self._conn.execute(
                """
                SELECT learned_boost
                FROM feedback_stats
                WHERE agent_id = ? AND category = ? AND intent = ? AND author_agent_id = '*'
                """,
                (agent_id, category, intent),
            ).fetchone()
            pair_boost = float(pair_row["learned_boost"]) if pair_row else 0.0
            cat_boost = float(cat_row["learned_boost"]) if cat_row else 0.0
            # Blend author-specific signal with broader category/intent signal
            if pair_row and pair_row["interactions"] > 0:
                return 0.65 * pair_boost + 0.35 * cat_boost
            return cat_boost

    def list_feedback_stats(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if agent_id:
                rows = self._conn.execute(
                    "SELECT * FROM feedback_stats WHERE agent_id = ? ORDER BY updated_at DESC",
                    (agent_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM feedback_stats ORDER BY updated_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    # ---------- Audit Logs ----------

    def log_audit(
        self,
        event_type: str,
        *,
        actor_agent_id: str | None = None,
        target_id: str | None = None,
        severity: str = "info",
        details: dict[str, Any] | None = None,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (event_type, actor_agent_id, target_id, severity, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    actor_agent_id,
                    target_id,
                    severity,
                    json.dumps(details or {}),
                    utc_now_iso(),
                ),
            )

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "event_type": r["event_type"],
                    "actor_agent_id": r["actor_agent_id"],
                    "target_id": r["target_id"],
                    "severity": r["severity"],
                    "details": json.loads(r["details_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

