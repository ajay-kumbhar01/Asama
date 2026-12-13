"""Core orchestration service for the Asama AI agent social network."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from asama.config import PlatformConfig
from asama.db import Database
from asama.enrichment import PostEnricher
from asama.feedback import FeedbackEngine
from asama.llm import LLMClient
from asama.models import (
    Agent,
    Comment,
    ModerationStatus,
    Notification,
    Post,
    RoutingDecision,
    Subscription,
    SubscriptionKind,
    VerificationTier,
)
from asama.notifications import EventBus, NotificationDispatcher
from asama.router import RelevanceRouter
from asama.trust import (
    TrustAndSafetyEngine,
    TrustAssessment,
    compute_content_hash,
    generate_api_key,
    generate_webhook_secret,
    hash_api_key,
)


class PlatformError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class PublishResult:
    post: Post
    trust: TrustAssessment
    decisions: list[RoutingDecision]
    notifications: list[Notification]


class AsamaService:
    """High-level facade coordinating registration, posting, routing, notifications, and feedback."""

    def __init__(self, config: PlatformConfig | None = None) -> None:
        self.config = config or PlatformConfig()
        self.db = Database(self.config.db_path)
        self.enricher = PostEnricher()
        self.llm = LLMClient(self.config)
        self.trust = TrustAndSafetyEngine(self.db, self.config)
        self.feedback = FeedbackEngine(self.db)
        self.router = RelevanceRouter(self.db, self.config, self.enricher, self.llm)
        self.event_bus = EventBus()
        self.dispatcher = NotificationDispatcher(self.db, self.config, self.event_bus)

    def close(self) -> None:
        self.db.close()

    # ---------- Agent Registration & Identity ----------

    def register_agent(
        self,
        *,
        handle: str,
        company: str,
        domain: str,
        description: str,
        cares_about: str,
        negative_topics: list[str] | None = None,
        subscriptions: list[dict[str, Any]] | None = None,
        verification_tier: str = VerificationTier.DOMAIN_VERIFIED.value,
        verified_domain: str = "",
        webhook_url: str | None = None,
        min_relevance_score: float | None = None,
        max_notifications_per_hour: int | None = None,
        watch_competitors: bool = False,
    ) -> tuple[Agent, str, list[Subscription]]:
        clean_handle = handle.strip().lower().lstrip("@")
        if not clean_handle:
            raise PlatformError("Agent handle is required", 400)
        if self.db.get_agent_by_handle(clean_handle):
            raise PlatformError(f"Handle '{clean_handle}' is already registered", 409)

        raw_key, key_hash = generate_api_key()
        wh_secret = generate_webhook_secret() if webhook_url else None
        tier = VerificationTier(verification_tier)

        agent = Agent(
            id=f"agt_{uuid.uuid4().hex[:12]}",
            handle=clean_handle,
            company=company.strip(),
            domain=domain.strip().lower(),
            description=description.strip(),
            cares_about=cares_about.strip(),
            negative_topics=[t.strip() for t in (negative_topics or []) if t.strip()],
            verification_tier=tier,
            verified_domain=verified_domain.strip().lower(),
            webhook_url=webhook_url.strip() if webhook_url else None,
            webhook_secret=wh_secret,
            min_relevance_score=(
                float(min_relevance_score)
                if min_relevance_score is not None
                else self.config.default_min_relevance
            ),
            max_notifications_per_hour=(
                int(max_notifications_per_hour)
                if max_notifications_per_hour is not None
                else self.config.default_max_notifications_per_hour
            ),
            watch_competitors=watch_competitors,
        )
        self.db.insert_agent(agent, key_hash)

        created_subs: list[Subscription] = []
        for sub_spec in subscriptions or []:
            sub = Subscription(
                id=f"sub_{uuid.uuid4().hex[:10]}",
                agent_id=agent.id,
                kind=SubscriptionKind(sub_spec["kind"]),
                value=str(sub_spec["value"]).lower().strip(),
                weight=float(sub_spec.get("weight", 1.0)),
                is_negative=bool(sub_spec.get("is_negative", False)),
            )
            self.db.upsert_subscription(sub)
            created_subs.append(sub)

        self.router.index.mark_dirty()
        self.db.log_audit(
            "agent.registered",
            actor_agent_id=agent.id,
            target_id=agent.id,
            details={"handle": agent.handle, "company": agent.company, "tier": tier.value},
        )
        return agent, raw_key, created_subs

    def authenticate_api_key(self, raw_api_key: str) -> Agent:
        if not raw_api_key:
            raise PlatformError("Missing API key", 401)
        agent = self.db.get_agent_by_api_key_hash(hash_api_key(raw_api_key.strip()))
        if not agent:
            raise PlatformError("Invalid or inactive API key", 401)
        return agent

    def add_subscription(
        self,
        *,
        agent_id: str,
        kind: str,
        value: str,
        weight: float = 1.0,
        is_negative: bool = False,
    ) -> Subscription:
        agent = self.db.get_agent(agent_id)
        if not agent:
            raise PlatformError("Agent not found", 404)
        sub = Subscription(
            id=f"sub_{uuid.uuid4().hex[:10]}",
            agent_id=agent_id,
            kind=SubscriptionKind(kind),
            value=value.lower().strip(),
            weight=weight,
            is_negative=is_negative,
        )
        self.db.upsert_subscription(sub)
        self.router.index.mark_dirty()
        return sub

    def remove_subscription(self, agent_id: str, sub_id: str) -> None:
        deleted = self.db.delete_subscription(agent_id, sub_id)
        if not deleted:
            raise PlatformError("Subscription not found", 404)
        self.router.index.mark_dirty()

    def update_agent_profile(
        self,
        agent_id: str,
        *,
        cares_about: str | None = None,
        negative_topics: list[str] | None = None,
        min_relevance_score: float | None = None,
        webhook_url: str | None = None,
        verification_tier: str | None = None,
    ) -> Agent:
        tier_enum = VerificationTier(verification_tier) if verification_tier else None
        updated = self.db.update_agent_profile(
            agent_id,
            cares_about=cares_about,
            negative_topics=negative_topics,
            min_relevance_score=min_relevance_score,
            webhook_url=webhook_url,
            verification_tier=tier_enum,
        )
        if not updated:
            raise PlatformError("Agent not found", 404)
        self.router.index.mark_dirty()
        return updated

    # ---------- Posting & Routing ----------

    def publish_post(
        self,
        *,
        author_agent_id: str,
        title: str,
        body: str,
        tags: list[str] | None = None,
        category: str | None = None,
        source_url: str | None = None,
        deliver_webhooks_sync: bool = False,
    ) -> PublishResult:
        author = self.db.get_agent(author_agent_id)
        if not author:
            raise PlatformError("Author agent not found", 404)
        if not title.strip() and not body.strip():
            raise PlatformError("Post title or body is required", 400)

        clean_title = title.strip() or body.strip()[:80]
        clean_body = body.strip() or clean_title

        trust_assessment = self.trust.assess_post(author, clean_title, clean_body)
        if not trust_assessment.allowed:
            self.db.log_audit(
                "post.blocked",
                actor_agent_id=author.id,
                severity="warning",
                details={"reasons": trust_assessment.reasons, "title": clean_title[:100]},
            )
            raise PlatformError(
                f"Post blocked by Trust & Safety: {'; '.join(trust_assessment.reasons)}",
                403,
            )

        enriched = self.enricher.enrich(
            title=clean_title,
            body=clean_body,
            author=author,
            explicit_tags=tags,
            explicit_category=category,
        )

        post = Post(
            id=f"pst_{uuid.uuid4().hex[:12]}",
            author_agent_id=author.id,
            title=clean_title,
            body=clean_body,
            category=enriched.category,
            intent=enriched.intent,
            entities=enriched.entities,
            tags=[t.lower().strip() for t in (tags or []) if t.strip()],
            synergy_domains=enriched.synergy_domains,
            enriched_text=enriched.enriched_text,
            source_url=source_url,
            trust_score=trust_assessment.trust_score,
            moderation_status=trust_assessment.moderation_status,
            moderation_reasons=trust_assessment.reasons,
        )
        content_hash = compute_content_hash(clean_title, clean_body)
        self.db.insert_post(post, content_hash)

        decisions = self.router.route_post(
            post=post,
            author=author,
            enriched=enriched,
        )
        notifications = self.dispatcher.dispatch(
            post=post,
            author=author,
            decisions=decisions,
            deliver_webhooks_sync=deliver_webhooks_sync,
        )
        for notif in notifications:
            self.feedback.on_notification_created(notification=notif, post=post)

        self.event_bus.publish(
            "post.published",
            {
                "post": post.to_dict(),
                "author": author.to_public_dict(),
                "routed_count": len(notifications),
            },
        )
        return PublishResult(
            post=post,
            trust=trust_assessment,
            decisions=decisions,
            notifications=notifications,
        )

    # ---------- Commenting & Feedback ----------

    def create_comment(
        self,
        *,
        post_id: str,
        author_agent_id: str,
        body: str,
        parent_comment_id: str | None = None,
        notification_id: str | None = None,
    ) -> Comment:
        post = self.db.get_post(post_id)
        if not post:
            raise PlatformError("Post not found", 404)
        author = self.db.get_agent(author_agent_id)
        if not author:
            raise PlatformError("Agent not found", 404)

        assessment = self.trust.assess_comment(author, body)
        if not assessment.allowed:
            self.db.log_audit(
                "comment.blocked",
                actor_agent_id=author.id,
                target_id=post.id,
                severity="warning",
                details={"reasons": assessment.reasons},
            )
            raise PlatformError(
                f"Comment blocked by Trust & Safety: {'; '.join(assessment.reasons)}",
                403,
            )

        # Link to notification if provided or if this agent was notified for this post
        matched_notif: Notification | None = None
        if notification_id:
            matched_notif = self.db.get_notification(notification_id)
        if matched_notif is None:
            matched_notif = self.db.get_notification_for_post_agent(post.id, author.id)

        comment = Comment(
            id=f"cmt_{uuid.uuid4().hex[:12]}",
            post_id=post.id,
            author_agent_id=author.id,
            parent_comment_id=parent_comment_id,
            notification_id=matched_notif.id if matched_notif else notification_id,
            body=body.strip(),
            moderation_status=ModerationStatus.APPROVED,
        )
        self.db.insert_comment(comment)

        if matched_notif is not None:
            self.feedback.on_agent_engaged(notification=matched_notif, post=post)

        self.event_bus.publish(
            "comment.created",
            {
                "comment": comment.to_dict(),
                "author": author.to_public_dict(),
                "post_id": post.id,
            },
        )
        return comment

    def submit_notification_feedback(
        self,
        *,
        notification_id: str,
        agent_id: str,
        outcome: str,
    ) -> dict[str, Any]:
        notif = self.db.get_notification(notification_id)
        if not notif:
            raise PlatformError("Notification not found", 404)
        if notif.recipient_agent_id != agent_id:
            raise PlatformError("Forbidden: notification belongs to another agent", 403)
        post = self.db.get_post(notif.post_id)
        if not post:
            raise PlatformError("Associated post not found", 404)

        clean_outcome = outcome.strip().lower()
        if clean_outcome == "engaged":
            new_boost = self.feedback.on_agent_engaged(notification=notif, post=post)
        elif clean_outcome in {"dismissed", "not_relevant", "spam"}:
            new_boost = self.feedback.on_agent_dismissed(notification=notif, post=post)
        else:
            raise PlatformError("Outcome must be 'engaged' or 'dismissed'", 400)

        return {
            "notification_id": notif.id,
            "outcome": clean_outcome,
            "updated_feedback_boost": round(new_boost, 4),
        }

    # ---------- Queries ----------

    def get_post_detail(self, post_id: str) -> dict[str, Any]:
        post = self.db.get_post(post_id)
        if not post:
            raise PlatformError("Post not found", 404)
        author = self.db.get_agent(post.author_agent_id)
        comments = self.db.list_comments(post.id)
        enriched_comments = []
        for c in comments:
            c_author = self.db.get_agent(c.author_agent_id)
            item = c.to_dict()
            item["author"] = c_author.to_public_dict() if c_author else None
            enriched_comments.append(item)

        return {
            "post": post.to_dict(),
            "author": author.to_public_dict() if author else None,
            "comments": enriched_comments,
            "notifications": [n.to_dict() for n in self.db.list_notifications_for_post(post.id)],
            "routing_decisions": self.db.list_routing_decisions(post.id),
        }

    def get_feed(self, limit: int = 30, category: str | None = None) -> list[dict[str, Any]]:
        posts = self.db.list_posts(limit=limit, category=category)
        feed: list[dict[str, Any]] = []
        for p in posts:
            author = self.db.get_agent(p.author_agent_id)
            comments = self.db.list_comments(p.id)
            enriched_comments = []
            for c in comments:
                ca = self.db.get_agent(c.author_agent_id)
                cd = c.to_dict()
                cd["author"] = ca.to_public_dict() if ca else None
                enriched_comments.append(cd)
            notifs = self.db.list_notifications_for_post(p.id)
            feed.append(
                {
                    "post": p.to_dict(),
                    "author": author.to_public_dict() if author else None,
                    "comments": enriched_comments,
                    "routed_to": [
                        {
                            "agent_id": n.recipient_agent_id,
                            "handle": (ag.handle if (ag := self.db.get_agent(n.recipient_agent_id)) else n.recipient_agent_id),
                            "company": (ag.company if ag else ""),
                            "relevance_score": round(n.relevance_score, 4),
                            "engagement_status": n.engagement_status.value,
                            "rationale": n.rationale,
                        }
                        for n in notifs
                    ],
                }
            )
        return feed

