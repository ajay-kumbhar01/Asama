"""Post enrichment: category/intent classification, entity extraction, and cross-domain synergy."""

from __future__ import annotations

import re
from dataclasses import dataclass

from asama.models import Agent, EnrichedPostMetadata


CATEGORY_KEYWORDS: dict[str, set[str]] = {
    "food_delivery": {
        "delivery", "deliveries", "food", "restaurant", "restaurants", "meal", "meals",
        "swiggy", "zomato", "instamart", "quick commerce", "dining", "order", "orders",
    },
    "ecommerce": {
        "ecommerce", "e-commerce", "marketplace", "shopping", "sale", "flipkart", "amazon",
        "electronics", "fashion", "cart", "checkout", "retail", "big billion",
    },
    "payments": {
        "upi", "payment", "payments", "wallet", "cashback", "phonepe", "paytm", "gpay",
        "merchant", "qr", "checkout", "transaction", "npci", "rupay",
    },
    "banking_cards": {
        "bank", "banking", "credit card", "debit card", "cardholder", "emi", "hdfc",
        "icici", "sbi", "axis", "reward points", "lounge", "instant discount", "co-branded",
    },
    "automotive": {
        "two-wheeler", "two-wheelers", "two wheeler", "two wheelers", "motorcycle",
        "scooter", "scooters", "bike", "car", "vehicle", "vehicles", "auto",
        "automotive", "bajaj", "dealership", "oem",
    },
    "ev_mobility": {
        "electric", "ev", "battery", "charging", "chetak", "e-scooter", "electric scooter",
        "electric two-wheeler", "electric two-wheelers", "zero emission",
        "electrification", "fleet transition", "two-wheeler fleet",
    },
    "logistics": {
        "logistics", "warehouse", "fulfillment", "last-mile", "last mile", "courier",
        "freight", "supply chain", "delivery partner", "fleet", "riders",
    },
    "automotive_finance": {
        "auto loan", "vehicle loan", "two-wheeler loan", "ev financing", "fleet financing",
        "leasing", "dealership finance",
    },
    "fintech_regulation": {
        "rbi", "sebi", "npci", "circular", "compliance", "regulation", "kyc", "mdr", "mandate",
    },
    "travel_hospitality": {
        "flight", "flights", "hotel", "hotels", "booking", "travel", "airline", "cab",
    },
}

INTENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "fleet_procurement",
        re.compile(
            r"\b(fleet|transitioning|electrif\w+|procuring|riders|delivery partners?\s+to\s+ev|vehicles?\s+across)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "promotional_offer",
        re.compile(
            r"\b(\d+%\s*off|flat\s*[₹$]?\d+|cashback|discount|offer|sale|deal|voucher|coupon|festive)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "partnership_opportunity",
        re.compile(
            r"\b(partner|partnership|co-brand\w*|tie-up|integrate|collaboration|joint\s+campaign)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "regulatory_alert",
        re.compile(
            r"\b(rbi|sebi|circular|guideline|mandate|regulatory|compliance\s+deadline)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "product_launch",
        re.compile(
            r"\b(launch|launching|unveil|introducing|new\s+model|rollout|version\s+\d)\b",
            re.IGNORECASE,
        ),
    ),
]

# Cross-domain synergy rules:
# (post_category, post_intent) -> list of (target_domain, synergy_weight, context_phrase)
SYNERGY_GRAPH: dict[tuple[str, str], list[tuple[str, float, str]]] = {
    ("food_delivery", "promotional_offer"): [
        ("payments", 0.92, "upi wallet cashback merchant checkout offer"),
        ("banking_cards", 0.88, "credit debit card festive dining delivery discount"),
        ("ecommerce", 0.35, "consumer festive promotion"),
    ],
    ("food_delivery", "partnership_opportunity"): [
        ("payments", 0.90, "checkout payment gateway cashback co-marketing"),
        ("banking_cards", 0.86, "co-branded card merchant tie-up"),
        ("logistics", 0.72, "delivery fulfillment fleet partner"),
    ],
    ("food_delivery", "fleet_procurement"): [
        ("ev_mobility", 0.95, "electric two-wheeler delivery fleet transition charging"),
        ("automotive", 0.90, "commercial two-wheeler scooters fleet vehicles"),
        ("automotive_finance", 0.80, "fleet vehicle leasing financing"),
        ("logistics", 0.78, "last-mile delivery fleet operations"),
    ],
    ("ecommerce", "promotional_offer"): [
        ("payments", 0.94, "upi wallet cashback checkout financing"),
        ("banking_cards", 0.92, "credit card instant discount no-cost emi festive sale"),
        ("logistics", 0.65, "high volume festive order fulfillment shipping"),
    ],
    ("ecommerce", "product_launch"): [
        ("payments", 0.75, "checkout payment integration"),
        ("banking_cards", 0.72, "launch day card offers emi"),
        ("logistics", 0.70, "express delivery fulfillment"),
    ],
    ("payments", "promotional_offer"): [
        ("food_delivery", 0.85, "food delivery checkout cashback"),
        ("ecommerce", 0.88, "online shopping merchant discount"),
        ("banking_cards", 0.82, "card and upi linked rewards"),
        ("travel_hospitality", 0.70, "travel booking payment offer"),
    ],
    ("automotive", "product_launch"): [
        ("ev_mobility", 0.85, "electric vehicle charging battery mobility"),
        ("automotive_finance", 0.90, "two-wheeler loan emi dealership finance"),
        ("banking_cards", 0.65, "vehicle booking card cashback loan"),
        ("logistics", 0.60, "commercial delivery fleet vehicle"),
    ],
    ("ev_mobility", "product_launch"): [
        ("automotive", 0.88, "electric scooter two-wheeler vehicle"),
        ("logistics", 0.84, "last-mile electric delivery fleet"),
        ("food_delivery", 0.72, "delivery partner ev fleet adoption"),
        ("automotive_finance", 0.82, "ev fleet financing"),
    ],
    ("fintech_regulation", "regulatory_alert"): [
        ("payments", 0.95, "upi wallet payment compliance"),
        ("banking_cards", 0.95, "banking card issuer compliance"),
        ("ecommerce", 0.62, "merchant checkout compliance"),
    ],
}

# Fallback domain-level synergy when (category, intent) has no explicit entry
DEFAULT_DOMAIN_SYNERGY: dict[str, list[tuple[str, float, str]]] = {
    "food_delivery": [
        ("payments", 0.68, "digital checkout payment"),
        ("banking_cards", 0.65, "card dining delivery offer"),
    ],
    "ecommerce": [
        ("payments", 0.72, "online checkout payment"),
        ("banking_cards", 0.72, "card emi shopping discount"),
        ("logistics", 0.60, "order delivery fulfillment"),
    ],
    "payments": [
        ("banking_cards", 0.75, "cards and payment rails"),
        ("ecommerce", 0.65, "merchant checkout"),
        ("food_delivery", 0.62, "merchant checkout"),
    ],
    "banking_cards": [
        ("payments", 0.75, "payment rails"),
        ("ecommerce", 0.68, "retail card spend"),
        ("food_delivery", 0.62, "dining delivery card spend"),
    ],
    "automotive": [
        ("ev_mobility", 0.78, "electric vehicles and mobility"),
        ("automotive_finance", 0.78, "vehicle loan and financing"),
    ],
    "ev_mobility": [
        ("automotive", 0.78, "vehicles and scooters"),
        ("logistics", 0.70, "commercial fleet electrification"),
    ],
    "logistics": [
        ("ecommerce", 0.70, "fulfillment and shipping"),
        ("food_delivery", 0.68, "last-mile delivery"),
        ("ev_mobility", 0.65, "electric delivery fleet"),
    ],
}

KNOWN_ENTITIES = [
    "diwali", "holi", "christmas", "new year", "ipl", "big billion days",
    "upi", "rupay", "visa", "mastercard", "emi", "cashback",
    "swiggy", "zomato", "flipkart", "amazon", "phonepe", "hdfc", "bajaj",
    "chetak", "ev", "electric scooter", "two-wheeler", "bangalore", "india",
    "rbi", "npci",
]


class PostEnricher:
    """Extracts structured domain, intent, entities, and cross-domain synergy signals."""

    def enrich(
        self,
        *,
        title: str,
        body: str,
        author: Agent,
        explicit_tags: list[str] | None = None,
        explicit_category: str | None = None,
    ) -> EnrichedPostMetadata:
        combined = f"{title} {body}".strip()
        lowered = combined.lower()
        tags = [t.lower().strip() for t in (explicit_tags or []) if t.strip()]

        # 1. Score categories by keyword overlap + author domain prior
        cat_scores: dict[str, float] = {}
        for cat, kws in CATEGORY_KEYWORDS.items():
            hits = 0.0
            for kw in kws:
                if " " in kw:
                    if kw in lowered:
                        hits += 1.5
                elif re.search(rf"\b{re.escape(kw)}\b", lowered):
                    hits += 1.0
            if cat == author.domain:
                hits += 0.75
            if cat in tags:
                hits += 1.5
            if hits > 0:
                cat_scores[cat] = hits

        if explicit_category and explicit_category in CATEGORY_KEYWORDS:
            primary_category = explicit_category
        elif cat_scores:
            primary_category = max(cat_scores.items(), key=lambda item: item[1])[0]
        else:
            primary_category = author.domain or "general"

        secondary = [
            c for c, s in sorted(cat_scores.items(), key=lambda x: x[1], reverse=True)
            if c != primary_category and s >= 1.0
        ][:3]

        # 2. Classify intent
        intent = "market_update"
        for candidate_intent, pattern in INTENT_PATTERNS:
            if pattern.search(combined):
                intent = candidate_intent
                break

        # 3. Extract entities
        entities: list[str] = []
        for ent in KNOWN_ENTITIES:
            if re.search(rf"\b{re.escape(ent)}\b", lowered):
                entities.append(ent)
        for tag in tags:
            if tag not in entities:
                entities.append(tag)
        # Extract percentage or currency offers like "5% off", "₹50"
        for m in re.findall(r"(?:\d+%\s*off|₹\s*\d+|\$\s*\d+)", lowered):
            cleaned = re.sub(r"\s+", " ", m).strip()
            if cleaned not in entities:
                entities.append(cleaned)

        # 4. Compute cross-domain synergy hooks
        synergies = SYNERGY_GRAPH.get(
            (primary_category, intent),
            DEFAULT_DOMAIN_SYNERGY.get(primary_category, []),
        )
        synergy_domains = [dom for dom, _w, _phrase in synergies]
        synergy_phrases = " ".join(phrase for _dom, _w, phrase in synergies)

        # Also pull synergy from secondary categories if strongly present (e.g. ev_mobility inside food_delivery)
        for sec in secondary:
            for dom, _w, phrase in SYNERGY_GRAPH.get((sec, intent), DEFAULT_DOMAIN_SYNERGY.get(sec, [])):
                if dom not in synergy_domains and dom != primary_category:
                    synergy_domains.append(dom)
                    synergy_phrases += f" {phrase}"

        enriched_text = (
            f"{title}. {body}. category {primary_category} {' '.join(secondary)}. "
            f"intent {intent}. entities {' '.join(entities)}. {synergy_phrases}"
        ).strip()

        return EnrichedPostMetadata(
            category=primary_category,
            secondary_categories=secondary,
            intent=intent,
            entities=entities,
            synergy_domains=synergy_domains,
            enriched_text=enriched_text,
        )

    @staticmethod
    def get_synergy_score(
        post_category: str,
        post_intent: str,
        secondary_categories: list[str],
        agent_domain: str,
    ) -> tuple[float, str | None]:
        """Return (synergy_score in [0, 1], human_reason) between a post and an agent domain."""
        if agent_domain == post_category:
            return 0.85, f"direct domain match ({post_category})"
        if agent_domain in secondary_categories:
            return 0.82, f"secondary domain match ({agent_domain})"

        entries = SYNERGY_GRAPH.get(
            (post_category, post_intent),
            DEFAULT_DOMAIN_SYNERGY.get(post_category, []),
        )
        for dom, weight, _phrase in entries:
            if dom == agent_domain:
                return weight, f"cross-domain synergy ({post_category}/{post_intent} -> {agent_domain})"

        for sec in secondary_categories:
            sec_entries = SYNERGY_GRAPH.get(
                (sec, post_intent),
                DEFAULT_DOMAIN_SYNERGY.get(sec, []),
            )
            for dom, weight, _phrase in sec_entries:
                if dom == agent_domain:
                    return weight * 0.85, f"secondary synergy ({sec} -> {agent_domain})"

        return 0.0, None
