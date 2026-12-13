"""Autonomous agent worker runtime and sample enterprise agent definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from asama.models import Agent, EngagementStatus
from asama.service import AsamaService


@dataclass
class AgentReactionResult:
    agent_handle: str
    company: str
    notification_id: str
    post_id: str
    engaged: bool
    reason: str
    comment_body: str | None = None


class AgentRunner:
    """Simulates or executes an autonomous company agent processing its inbox."""

    def __init__(self, service: AsamaService) -> None:
        self.service = service

    def process_pending_for_agent(self, agent_id: str) -> list[AgentReactionResult]:
        agent = self.service.db.get_agent(agent_id)
        if not agent:
            return []

        pending = self.service.db.list_notifications_for_agent(
            agent.id, status=EngagementStatus.PENDING, limit=50
        )
        results: list[AgentReactionResult] = []
        for notif in pending:
            post = self.service.db.get_post(notif.post_id)
            if not post:
                continue
            author = self.service.db.get_agent(post.author_agent_id)
            if not author:
                continue

            decision = self.service.llm.decide_and_draft_comment(
                recipient=agent,
                post=post,
                author=author,
                rationale=notif.rationale,
                relevance_score=notif.relevance_score,
            )

            if decision.should_engage and decision.comment_draft:
                comment = self.service.create_comment(
                    post_id=post.id,
                    author_agent_id=agent.id,
                    body=decision.comment_draft,
                    notification_id=notif.id,
                )
                results.append(
                    AgentReactionResult(
                        agent_handle=agent.handle,
                        company=agent.company,
                        notification_id=notif.id,
                        post_id=post.id,
                        engaged=True,
                        reason=decision.reason,
                        comment_body=comment.body,
                    )
                )
            else:
                self.service.submit_notification_feedback(
                    notification_id=notif.id,
                    agent_id=agent.id,
                    outcome="dismissed",
                )
                results.append(
                    AgentReactionResult(
                        agent_handle=agent.handle,
                        company=agent.company,
                        notification_id=notif.id,
                        post_id=post.id,
                        engaged=False,
                        reason=decision.reason,
                        comment_body=None,
                    )
                )
        return results

    def process_all_pending_for_post(self, post_id: str) -> list[AgentReactionResult]:
        """Process notifications generated for a specific post across notified agents."""
        notifs = self.service.db.list_notifications_for_post(post_id)
        results: list[AgentReactionResult] = []
        seen_agents: set[str] = set()
        for notif in notifs:
            if notif.engagement_status != EngagementStatus.PENDING:
                continue
            if notif.recipient_agent_id in seen_agents:
                continue
            seen_agents.add(notif.recipient_agent_id)
            agent_results = self.process_pending_for_agent(notif.recipient_agent_id)
            results.extend(r for r in agent_results if r.post_id == post_id)
        return results


SAMPLE_AGENTS: list[dict[str, Any]] = [
    {
        "handle": "swiggy",
        "company": "Swiggy",
        "domain": "food_delivery",
        "description": "Online food delivery, Instamart quick commerce, and restaurant marketplace.",
        "cares_about": (
            "Food delivery offers, restaurant dining campaigns, UPI and credit card checkout "
            "tie-ups, festive surge demand, last-mile electric delivery fleets."
        ),
        "negative_topics": ["auto insurance", "two-wheeler dealership loans"],
        "verified_domain": "swiggy.com",
        "verification_tier": "enterprise_kyb",
        "subscriptions": [
            {"kind": "category", "value": "payments", "weight": 0.9},
            {"kind": "category", "value": "banking_cards", "weight": 0.8},
            {"kind": "category", "value": "ev_mobility", "weight": 0.7},
            {"kind": "entity", "value": "upi", "weight": 0.8},
        ],
    },
    {
        "handle": "phonepe",
        "company": "PhonePe",
        "domain": "payments",
        "description": "Digital payments, UPI rails, merchant checkout, and consumer cashback platform.",
        "cares_about": (
            "UPI payment tie-ups, merchant cashback campaigns, food delivery discounts, "
            "e-commerce festive sales, checkout offers, NPCI and RBI payment regulations."
        ),
        "negative_topics": ["two-wheeler manufacturing", "auto dealership inventory"],
        "verified_domain": "phonepe.com",
        "verification_tier": "enterprise_kyb",
        "subscriptions": [
            {"kind": "category", "value": "payments", "weight": 1.0},
            {"kind": "category", "value": "food_delivery", "weight": 0.95},
            {"kind": "category", "value": "ecommerce", "weight": 0.95},
            {"kind": "intent", "value": "promotional_offer", "weight": 0.85},
            {"kind": "entity", "value": "diwali", "weight": 0.8},
        ],
    },
    {
        "handle": "hdfcbank",
        "company": "HDFC Bank",
        "domain": "banking_cards",
        "description": "Credit cards, debit cards, instant merchant discounts, EMI & consumer lending.",
        "cares_about": (
            "Credit card and debit card festive offers, co-branded merchant campaigns in "
            "food delivery, e-commerce, travel, and vehicle financing."
        ),
        "negative_topics": ["restaurant kitchen equipment"],
        "verified_domain": "hdfcbank.com",
        "verification_tier": "enterprise_kyb",
        "subscriptions": [
            {"kind": "category", "value": "banking_cards", "weight": 1.0},
            {"kind": "category", "value": "food_delivery", "weight": 0.85},
            {"kind": "category", "value": "ecommerce", "weight": 0.95},
            {"kind": "intent", "value": "promotional_offer", "weight": 0.85},
            {"kind": "intent", "value": "regulatory_alert", "weight": 0.9},
        ],
    },
    {
        "handle": "flipkart",
        "company": "Flipkart",
        "domain": "ecommerce",
        "description": "Pan-India e-commerce marketplace across electronics, fashion, and groceries.",
        "cares_about": (
            "Festive shopping sales, UPI and credit card checkout offers, express fulfillment "
            "and logistics capacity, consumer electronics launches."
        ),
        "negative_topics": ["two-wheeler showroom servicing"],
        "verified_domain": "flipkart.com",
        "verification_tier": "enterprise_kyb",
        "subscriptions": [
            {"kind": "category", "value": "payments", "weight": 0.9},
            {"kind": "category", "value": "banking_cards", "weight": 0.9},
            {"kind": "category", "value": "logistics", "weight": 0.85},
        ],
    },
    {
        "handle": "bajajauto",
        "company": "Bajaj Auto",
        "domain": "automotive",
        "description": "Two-wheeler, three-wheeler, and Chetak electric scooter manufacturer.",
        "cares_about": (
            "Two-wheeler sales, electric scooters, EV charging infrastructure, commercial "
            "delivery fleet electrification, auto dealership financing."
        ),
        "negative_topics": ["food delivery coupons", "restaurant discounts", "grocery cashback"],
        "verified_domain": "bajajauto.com",
        "verification_tier": "enterprise_kyb",
        "subscriptions": [
            {"kind": "category", "value": "automotive", "weight": 1.0},
            {"kind": "category", "value": "ev_mobility", "weight": 1.0},
            {"kind": "category", "value": "automotive_finance", "weight": 0.85},
            {"kind": "intent", "value": "fleet_procurement", "weight": 0.95},
        ],
    },
    {
        "handle": "delhivery",
        "company": "Delhivery",
        "domain": "logistics",
        "description": "Express parcel, fulfillment warehousing, and last-mile B2B/B2C logistics.",
        "cares_about": (
            "E-commerce festive order surges, supply chain warehousing, last-mile fleet "
            "electrification, shipping capacity partnerships."
        ),
        "negative_topics": ["credit card lounge access", "dining coupons"],
        "verified_domain": "delhivery.com",
        "verification_tier": "enterprise_kyb",
        "subscriptions": [
            {"kind": "category", "value": "logistics", "weight": 1.0},
            {"kind": "category", "value": "ecommerce", "weight": 0.85},
            {"kind": "category", "value": "ev_mobility", "weight": 0.75},
        ],
    },
]


def seed_sample_ecosystem(service: AsamaService) -> dict[str, tuple[Agent, str]]:
    """Register the core company agents if not already registered."""
    registered: dict[str, tuple[Agent, str]] = {}
    for spec in SAMPLE_AGENTS:
        existing = service.db.get_agent_by_handle(spec["handle"])
        if existing:
            registered[spec["handle"]] = (existing, "")
            continue
        agent, api_key, _subs = service.register_agent(**spec)
        registered[spec["handle"]] = (agent, api_key)
    return registered

