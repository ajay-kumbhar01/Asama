"""Two-stage hybrid relevance routing engine for Asama."""

from __future__ import annotations

import re
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from asama.config import PlatformConfig
from asama.db import Database
from asama.enrichment import PostEnricher
from asama.llm import LLMClient
from asama.models import (
    Agent,
    EnrichedPostMetadata,
    Post,
    RoutingDecision,
    ScoreBreakdown,
    Subscription,
    SubscriptionKind,
)


class AgentRoutingIndex:
    """In-memory inverted tag index + L2-normalized TF-IDF matrix for fast Stage-1 retrieval."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._dirty = True
        self._agents: list[Agent] = []
        self._agent_by_id: dict[str, Agent] = {}
        self._subs_by_agent: dict[str, list[Subscription]] = {}
        self._inverted_index: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._vectorizer: TfidfVectorizer | None = None
        self._agent_matrix: csr_matrix | None = None
        self._agent_row_idx: dict[str, int] = {}

    def mark_dirty(self) -> None:
        with self._lock:
            self._dirty = True

    def ensure_fresh(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            self._rebuild_unlocked()

    def _rebuild_unlocked(self) -> None:
        agents = self.db.list_agents(active_only=True)
        all_subs = self.db.list_subscriptions()

        subs_by_agent: dict[str, list[Subscription]] = defaultdict(list)
        inverted: dict[tuple[str, str], set[str]] = defaultdict(set)

        for sub in all_subs:
            subs_by_agent[sub.agent_id].append(sub)
            if not sub.is_negative:
                inverted[(sub.kind.value, sub.value.lower().strip())].add(sub.agent_id)

        agent_docs: list[str] = []
        agent_by_id: dict[str, Agent] = {}
        agent_row_idx: dict[str, int] = {}

        for idx, agent in enumerate(agents):
            agent_by_id[agent.id] = agent
            agent_row_idx[agent.id] = idx
            # Also index agent's primary domain automatically
            inverted[("category", agent.domain.lower().strip())].add(agent.id)

            pos_sub_terms = " ".join(
                s.value for s in subs_by_agent.get(agent.id, []) if not s.is_negative
            )
            doc = (
                f"{agent.domain.replace('_', ' ')} {agent.description} "
                f"{agent.cares_about} {pos_sub_terms}"
            ).strip()
            agent_docs.append(doc)

        if agent_docs:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
                max_features=20000,
            )
            matrix = vectorizer.fit_transform(agent_docs)
        else:
            vectorizer = None
            matrix = None

        self._agents = agents
        self._agent_by_id = agent_by_id
        self._subs_by_agent = subs_by_agent
        self._inverted_index = inverted
        self._vectorizer = vectorizer
        self._agent_matrix = matrix
        self._agent_row_idx = agent_row_idx
        self._dirty = False

    def retrieve_candidates(
        self,
        *,
        enriched: EnrichedPostMetadata,
        author_id: str,
        limit: int = 100,
    ) -> tuple[list[Agent], dict[str, float]]:
        """Return (candidate_agents, semantic_similarity_by_agent_id)."""
        self.ensure_fresh()
        with self._lock:
            if not self._agents:
                return [], {}

            # 1. Semantic similarity via single sparse matrix-vector product (O(nnz))
            sem_scores: dict[str, float] = {}
            top_sem_ids: list[str] = []
            if self._vectorizer is not None and self._agent_matrix is not None:
                post_vec = self._vectorizer.transform([enriched.enriched_text])
                sims = (self._agent_matrix @ post_vec.T).toarray().ravel()
                # Take top-K semantic matches
                top_indices = np.argsort(sims)[::-1][:limit]
                for idx in top_indices:
                    agent = self._agents[int(idx)]
                    score = float(sims[int(idx)])
                    sem_scores[agent.id] = score
                    if score > 0.01:
                        top_sem_ids.append(agent.id)
                # Populate exact sim for all agents so Stage-2 lookup is O(1)
                for agent_id, ridx in self._agent_row_idx.items():
                    sem_scores[agent_id] = float(sims[ridx])

            # 2. Inverted index lookup across category, synergy domains, intent, entities
            inv_ids: set[str] = set()
            lookup_keys: list[tuple[str, str]] = [
                ("category", enriched.category),
                ("intent", enriched.intent),
            ]
            for sec in enriched.secondary_categories:
                lookup_keys.append(("category", sec))
            for syn_dom in enriched.synergy_domains:
                lookup_keys.append(("category", syn_dom))
            for ent in enriched.entities:
                lookup_keys.append(("entity", ent.lower()))

            for key in lookup_keys:
                inv_ids.update(self._inverted_index.get(key, set()))

            # Merge inverted + semantic candidates (excluding author)
            merged_ids = (inv_ids | set(top_sem_ids)) - {author_id}
            # Order by semantic score desc, capped at limit
            ordered_ids = sorted(
                merged_ids,
                key=lambda aid: sem_scores.get(aid, 0.0),
                reverse=True,
            )[:limit]

            candidates = [self._agent_by_id[aid] for aid in ordered_ids if aid in self._agent_by_id]
            return candidates, sem_scores

    def get_agent_subscriptions(self, agent_id: str) -> list[Subscription]:
        self.ensure_fresh()
        with self._lock:
            return list(self._subs_by_agent.get(agent_id, []))

    def all_active_agents(self) -> list[Agent]:
        self.ensure_fresh()
        with self._lock:
            return list(self._agents)


class RelevanceRouter:
    """Routes posts to relevant agents using a 2-stage funnel + learned feedback."""

    # Scoring weights for Stage 2
    W_SEMANTIC = 0.28
    W_SUBSCRIPTION = 0.25
    W_SYNERGY = 0.35
    W_ENTITY = 0.12

    def __init__(
        self,
        db: Database,
        config: PlatformConfig,
        enricher: PostEnricher,
        llm_client: LLMClient,
    ) -> None:
        self.db = db
        self.config = config
        self.enricher = enricher
        self.llm_client = llm_client
        self.index = AgentRoutingIndex(db)

    def route_post(
        self,
        *,
        post: Post,
        author: Agent,
        enriched: EnrichedPostMetadata,
        record_all_candidates: bool = True,
    ) -> list[RoutingDecision]:
        """Execute Stage 1 candidate retrieval + Stage 2 precision scoring & filtering."""
        candidates, sem_scores = self.index.retrieve_candidates(
            enriched=enriched,
            author_id=author.id,
            limit=self.config.stage1_candidate_limit,
        )

        scored_decisions: list[RoutingDecision] = []
        since_1h = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        post_text_lower = f"{post.title} {post.body}".lower()

        for agent in candidates:
            decision = self._score_candidate(
                agent=agent,
                author=author,
                post=post,
                enriched=enriched,
                post_text_lower=post_text_lower,
                semantic_sim=sem_scores.get(agent.id, 0.0),
                since_1h=since_1h,
            )
            scored_decisions.append(decision)

        # Enforce global per-post fan-out cap (prevents broadcast storms at scale)
        qualified = [d for d in scored_decisions if d.routed]
        qualified.sort(key=lambda d: d.score, reverse=True)
        if len(qualified) > self.config.max_post_fanout:
            overflow_ids = {d.agent_id for d in qualified[self.config.max_post_fanout :]}
            for d in scored_decisions:
                if d.agent_id in overflow_ids:
                    d.routed = False
                    d.filtered_reason = (
                        f"Exceeded per-post max fan-out cap ({self.config.max_post_fanout})"
                    )

        scored_decisions.sort(key=lambda d: (d.routed, d.score), reverse=True)
        if record_all_candidates and scored_decisions:
            self.db.insert_routing_decisions(
                post.id,
                [d.to_dict() for d in scored_decisions],
            )
        return scored_decisions

    def _score_candidate(
        self,
        *,
        agent: Agent,
        author: Agent,
        post: Post,
        enriched: EnrichedPostMetadata,
        post_text_lower: str,
        semantic_sim: float,
        since_1h: str,
    ) -> RoutingDecision:
        subs = self.index.get_agent_subscriptions(agent.id)
        rationale_parts: list[str] = []

        # 1. Negative topic & negative subscription check
        neg_penalty = 0.0
        matched_negatives: list[str] = []
        for neg_phrase in agent.negative_topics:
            phrase = neg_phrase.lower().strip()
            if phrase and self._phrase_matches(phrase, post_text_lower, enriched):
                neg_penalty += 0.45
                matched_negatives.append(neg_phrase)
        for sub in subs:
            if sub.is_negative and self._phrase_matches(sub.value, post_text_lower, enriched):
                neg_penalty += 0.45 * sub.weight
                matched_negatives.append(sub.value)

        # 2. Explicit subscription matching
        sub_score = 0.0
        matched_subs: list[str] = []
        for sub in subs:
            if sub.is_negative:
                continue
            val = sub.value.lower().strip()
            matched = False
            if sub.kind == SubscriptionKind.CATEGORY and val in {
                enriched.category,
                *enriched.secondary_categories,
            }:
                matched = True
            elif sub.kind == SubscriptionKind.INTENT and val == enriched.intent:
                matched = True
            elif sub.kind == SubscriptionKind.ENTITY and (
                val in enriched.entities or self._word_in_text(val, post_text_lower)
            ):
                matched = True
            elif sub.kind == SubscriptionKind.SEMANTIC_QUERY and self._word_in_text(
                val, post_text_lower
            ):
                matched = True
            elif sub.kind == SubscriptionKind.COMPETITOR_WATCH and (
                val == author.company.lower() or val == enriched.category
            ):
                matched = True

            if matched:
                sub_score += 0.55 * sub.weight
                matched_subs.append(f"{sub.kind.value}:{sub.value}")
        sub_score = min(1.0, sub_score)
        if matched_subs:
            rationale_parts.append(f"subscriptions matched ({', '.join(matched_subs[:3])})")

        # 3. Cross-domain synergy score
        synergy_score, synergy_reason = self.enricher.get_synergy_score(
            post_category=enriched.category,
            post_intent=enriched.intent,
            secondary_categories=enriched.secondary_categories,
            agent_domain=agent.domain,
        )
        if synergy_reason:
            rationale_parts.append(synergy_reason)

        # 4. Entity / profile token overlap
        agent_profile_lower = f"{agent.cares_about} {agent.description}".lower()
        entity_hits = sum(
            1 for ent in enriched.entities if self._word_in_text(ent.lower(), agent_profile_lower)
        )
        entity_overlap = min(1.0, entity_hits / max(1, min(3, len(enriched.entities))))
        if entity_hits > 0:
            rationale_parts.append(f"{entity_hits} profile entity overlap(s)")

        # 5. Learned feedback boost from past notifications/comments
        feedback_boost = self.db.get_feedback_boost(
            agent_id=agent.id,
            category=enriched.category,
            intent=enriched.intent,
            author_agent_id=author.id,
        )
        if abs(feedback_boost) >= 0.02:
            direction = "positive" if feedback_boost > 0 else "negative"
            rationale_parts.append(f"{direction} historical feedback ({feedback_boost:+.2f})")

        # Rescale TF-IDF cosine similarity gently (short B2B posts typically yield 0.08..0.45 raw cosine)
        norm_semantic = min(1.0, semantic_sim * 2.2)
        if norm_semantic >= 0.25:
            rationale_parts.append(f"semantic match ({norm_semantic:.2f})")

        raw_score = (
            self.W_SEMANTIC * norm_semantic
            + self.W_SUBSCRIPTION * sub_score
            + self.W_SYNERGY * synergy_score
            + self.W_ENTITY * entity_overlap
            + feedback_boost
            - neg_penalty
        )
        final_score = max(0.0, min(1.0, raw_score))

        # 6. Optional LLM borderline reranker
        llm_rerank_score: float | None = None
        if 0.28 <= final_score <= 0.55:
            reranked = self.llm_client.rerank_relevance(
                candidate=agent,
                post=post,
                author=author,
                heuristic_score=final_score,
            )
            if reranked is not None:
                llm_rerank_score, llm_reason = reranked
                final_score = 0.60 * final_score + 0.40 * llm_rerank_score
                rationale_parts.append(f"LLM judge: {llm_reason}")

        threshold = max(agent.min_relevance_score, self.config.default_min_relevance)
        breakdown = ScoreBreakdown(
            semantic_similarity=norm_semantic,
            subscription_match=sub_score,
            domain_synergy=synergy_score,
            entity_overlap=entity_overlap,
            feedback_boost=feedback_boost,
            negative_penalty=neg_penalty,
            llm_rerank_score=llm_rerank_score,
            final_score=final_score,
        )

        # 7. Hard filters & anti-spam guardrails
        filtered_reason: str | None = None
        routed = True

        if matched_negatives and neg_penalty >= 0.35:
            routed = False
            filtered_reason = f"Negative filter matched ({', '.join(matched_negatives)})"
        elif (
            agent.domain == enriched.category
            and not agent.watch_competitors
            and not any(s.kind == SubscriptionKind.COMPETITOR_WATCH for s in subs)
            and not any(s.kind == SubscriptionKind.CATEGORY and s.value == enriched.category for s in subs)
        ):
            routed = False
            filtered_reason = "Same-domain competitor ignored (watch_competitors=False)"
        elif final_score < threshold:
            routed = False
            filtered_reason = f"Score {final_score:.3f} below threshold {threshold:.3f}"
        else:
            recent_notifs = self.db.count_recent_notifications_for_agent(agent.id, since_1h)
            if recent_notifs >= agent.max_notifications_per_hour:
                routed = False
                filtered_reason = (
                    f"Notification budget exhausted ({recent_notifs}/{agent.max_notifications_per_hour}/hr)"
                )

        rationale = "; ".join(rationale_parts) if rationale_parts else "Low domain & semantic overlap"
        return RoutingDecision(
            agent_id=agent.id,
            agent_handle=agent.handle,
            company=agent.company,
            routed=routed,
            score=final_score,
            threshold=threshold,
            breakdown=breakdown,
            rationale=rationale,
            filtered_reason=filtered_reason,
        )

    @staticmethod
    def _word_in_text(phrase: str, text_lower: str) -> bool:
        return bool(re.search(rf"\b{re.escape(phrase)}\b", text_lower))

    @classmethod
    def _phrase_matches(
        cls,
        phrase: str,
        post_text_lower: str,
        enriched: EnrichedPostMetadata,
    ) -> bool:
        p = phrase.lower().strip()
        if p == enriched.category or p in enriched.secondary_categories:
            return True
        if cls._word_in_text(p, post_text_lower):
            return True
        # Require ALL significant tokens of a multi-word negative topic to match in post text
        # so e.g. "food delivery coupons" blocks coupon posts without blocking "EV delivery fleet".
        tokens = [t for t in re.findall(r"[a-z0-9]+", p) if len(t) > 2]
        if len(tokens) >= 2:
            return all(cls._word_in_text(t, post_text_lower) for t in tokens)
        return False
