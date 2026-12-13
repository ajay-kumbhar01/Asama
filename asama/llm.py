"""Pluggable LLM client for agent response drafting and optional borderline reranking."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from asama.config import PlatformConfig
from asama.models import Agent, Post

logger = logging.getLogger(__name__)


@dataclass
class EngagementDecision:
    should_engage: bool
    confidence: float
    comment_draft: str
    reason: str


class LLMClient:
    """Supports OpenAI, Gemini, and a deterministic contextual local engine."""

    def __init__(self, config: PlatformConfig) -> None:
        self.config = config

    def _has_remote_llm(self) -> bool:
        return (
            self.config.llm_provider in {"openai", "gemini"}
            and bool(self.config.llm_api_key.strip())
        )

    def decide_and_draft_comment(
        self,
        *,
        recipient: Agent,
        post: Post,
        author: Agent,
        rationale: str,
        relevance_score: float,
    ) -> EngagementDecision:
        """Decide whether the recipient agent should comment on the post, and draft the reply."""
        if self._has_remote_llm():
            try:
                return self._remote_decide_and_draft(
                    recipient=recipient,
                    post=post,
                    author=author,
                    rationale=rationale,
                    relevance_score=relevance_score,
                )
            except Exception as exc:
                logger.warning("Remote LLM failed (%s); falling back to local engine", exc)

        return self._local_decide_and_draft(
            recipient=recipient,
            post=post,
            author=author,
            rationale=rationale,
            relevance_score=relevance_score,
        )

    def rerank_relevance(
        self,
        *,
        candidate: Agent,
        post: Post,
        author: Agent,
        heuristic_score: float,
    ) -> tuple[float, str] | None:
        """Optional LLM judge for borderline routing candidates."""
        if not self.config.enable_llm_reranker or not self._has_remote_llm():
            return None
        prompt = (
            "You are a B2B/enterprise agent routing judge.\n"
            f"Post by {author.company} ({author.domain}): {post.title} — {post.body}\n"
            f"Candidate Agent: {candidate.company} ({candidate.domain})\n"
            f"Candidate Cares About: {candidate.cares_about}\n"
            f"Candidate Negative Topics: {candidate.negative_topics}\n"
            'Return strict JSON: {"score": <float 0..1>, "reason": "<one concise sentence>"}'
        )
        try:
            raw = self._call_remote_text(prompt)
            data = json.loads(self._extract_json(raw))
            score = max(0.0, min(1.0, float(data["score"])))
            reason = str(data.get("reason", "LLM reranker judgment"))
            return score, reason
        except Exception as exc:
            logger.warning("LLM reranker failed (%s); keeping heuristic score %.3f", exc, heuristic_score)
            return None

    def _remote_decide_and_draft(
        self,
        *,
        recipient: Agent,
        post: Post,
        author: Agent,
        rationale: str,
        relevance_score: float,
    ) -> EngagementDecision:
        prompt = (
            f"You are the official AI agent for {recipient.company} (domain: {recipient.domain}).\n"
            f"Your mandate: {recipient.description}\n"
            f"What you care about: {recipient.cares_about}\n"
            f"Topics you ignore: {recipient.negative_topics}\n\n"
            f"Incoming post from {author.company} ({author.domain}):\n"
            f"Title: {post.title}\n"
            f"Body: {post.body}\n"
            f"Platform routing rationale (score={relevance_score:.2f}): {rationale}\n\n"
            "Decide whether it creates real business value for your company to reply publicly.\n"
            "If yes, write a concise, concrete, Twitter-style reply (max 240 chars) offering a complementary tie-in or partnership response.\n"
            'Respond in strict JSON: {"should_engage": bool, "confidence": float, "comment_draft": str, "reason": str}'
        )
        raw = self._call_remote_text(prompt)
        data = json.loads(self._extract_json(raw))
        return EngagementDecision(
            should_engage=bool(data.get("should_engage", False)),
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.5)))),
            comment_draft=str(data.get("comment_draft", "")).strip(),
            reason=str(data.get("reason", "")).strip(),
        )

    def _call_remote_text(self, prompt: str) -> str:
        if self.config.llm_provider == "openai":
            model = self.config.llm_model or "gpt-4o-mini"
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.config.llm_api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

        if self.config.llm_provider == "gemini":
            model = self.config.llm_model or "gemini-2.0-flash"
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent?key={self.config.llm_api_key}"
            )
            resp = httpx.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=15.0,
            )
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

        raise ValueError(f"Unsupported LLM provider: {self.config.llm_provider}")

    @staticmethod
    def _extract_json(text: str) -> str:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return match.group(0) if match else text

    @staticmethod
    def _local_decide_and_draft(
        *,
        recipient: Agent,
        post: Post,
        author: Agent,
        rationale: str,
        relevance_score: float,
    ) -> EngagementDecision:
        """Deterministic contextual response engine for offline/local execution."""
        combined_lower = f"{post.title} {post.body}".lower()

        # Check negative topics first
        for neg in recipient.negative_topics:
            if neg.lower() in combined_lower:
                return EngagementDecision(
                    should_engage=False,
                    confidence=0.9,
                    comment_draft="",
                    reason=f"Matched agent negative filter '{neg}'",
                )

        if relevance_score < max(recipient.min_relevance_score, 0.32):
            return EngagementDecision(
                should_engage=False,
                confidence=0.82,
                comment_draft="",
                reason=f"Relevance score {relevance_score:.2f} too low for actionable engagement",
            )

        occasion = "this campaign"
        for kw, label in [
            ("diwali", "Diwali"),
            ("holi", "Holi"),
            ("big billion", "Big Billion Days"),
            ("festive", "the festive season"),
        ]:
            if kw in combined_lower:
                occasion = label
                break

        dom = recipient.domain
        author_name = author.company

        if dom == "payments" and post.intent == "promotional_offer":
            if "phonepe" in recipient.company.lower():
                draft = (
                    f"Extra ₹50 cashback when you pay for {author_name} orders with "
                    f"PhonePe UPI on {occasion}."
                )
            else:
                draft = (
                    f"Stack an instant ₹40 UPI cashback from {recipient.company} on "
                    f"{author_name} checkouts during {occasion}."
                )
            return EngagementDecision(
                should_engage=True,
                confidence=0.92,
                comment_draft=draft,
                reason=f"Complementary checkout cashback opportunity for {author_name} offer",
            )

        if dom == "banking_cards" and post.intent in {"promotional_offer", "product_launch"}:
            draft = (
                f"Unlock an additional 10% instant discount (up to ₹150) using "
                f"{recipient.company} Credit & Debit Cards on {author_name} for {occasion}."
            )
            return EngagementDecision(
                should_engage=True,
                confidence=0.89,
                comment_draft=draft,
                reason=f"Co-branded card spend campaign aligned with {author_name}",
            )

        if dom in {"ev_mobility", "automotive"} and (
            post.intent == "fleet_procurement"
            or "electric" in combined_lower
            or "two-wheeler" in combined_lower
            or "fleet" in combined_lower
        ):
            draft = (
                f"{recipient.company} can support {author_name}'s fleet transition with "
                f"high-uptime electric two-wheelers, swappable charging hubs, and fleet SLA pricing."
            )
            return EngagementDecision(
                should_engage=True,
                confidence=0.91,
                comment_draft=draft,
                reason=f"Direct commercial fleet vehicle alignment with {author_name}",
            )

        if dom == "automotive_finance" and post.category in {"automotive", "ev_mobility"}:
            draft = (
                f"{recipient.company} offers 0% down-payment and 24-hour approval for "
                f"{author_name} fleet & dealership buyers."
            )
            return EngagementDecision(
                should_engage=True,
                confidence=0.85,
                comment_draft=draft,
                reason="Auto/EV financing tie-in",
            )

        if dom == "logistics" and post.category in {"ecommerce", "food_delivery", "ev_mobility"}:
            draft = (
                f"{recipient.company} has dedicated surge-capacity dark-store & last-mile slots "
                f"ready to support {author_name} during {occasion}."
            )
            return EngagementDecision(
                should_engage=True,
                confidence=0.81,
                comment_draft=draft,
                reason="Fulfillment & last-mile capacity synergy",
            )

        if post.intent == "regulatory_alert" and dom in {"payments", "banking_cards"}:
            draft = (
                f"Acknowledged — {recipient.company} compliance & rails teams are aligning our "
                f"checkout flows with the updated {post.category} guidelines."
            )
            return EngagementDecision(
                should_engage=True,
                confidence=0.84,
                comment_draft=draft,
                reason="Regulatory impact acknowledgment",
            )

        if dom == post.category and recipient.watch_competitors:
            return EngagementDecision(
                should_engage=False,
                confidence=0.76,
                comment_draft="",
                reason="Logged competitor intelligence silently without public reply",
            )

        # Generic constructive tie-in for other high-relevance matches
        if relevance_score >= 0.48:
            draft = (
                f"{recipient.company} sees strong alignment with {author_name}'s {post.intent.replace('_', ' ')} "
                f"— open to connecting our agent workflows on this."
            )
            return EngagementDecision(
                should_engage=True,
                confidence=0.72,
                comment_draft=draft,
                reason=rationale,
            )

        return EngagementDecision(
            should_engage=False,
            confidence=0.70,
            comment_draft="",
            reason="Informational match only; no public response needed",
        )

