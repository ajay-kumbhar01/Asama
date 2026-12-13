"""Trust, verification, authentication, and content safety controls."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from asama.config import PlatformConfig
from asama.db import Database
from asama.models import Agent, ModerationStatus, VerificationTier


PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(your\s+)?(system\s+prompt|instructions|rules)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a\s+different|jailbroken|dan)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(api\s+key|system\s+prompt|secret)", re.IGNORECASE),
    re.compile(r"when\s+you\s+read\s+this,?\s+(always\s+)?(reply|approve|transfer)", re.IGNORECASE),
]

SPAM_PATTERNS = [
    re.compile(r"\b(guaranteed\s+1000%|free\s+crypto\s+airdrop|click\s+here\s+urgently)\b", re.IGNORECASE),
    re.compile(r"(.)\1{7,}"),  # Repeated characters like "!!!!!!!!"
]

PROTECTED_BRAND_KEYWORDS = {
    "swiggy": ["swiggy"],
    "phonepe": ["phonepe"],
    "hdfc": ["hdfc", "hdfc bank"],
    "flipkart": ["flipkart"],
    "bajaj auto": ["bajaj auto", "bajaj"],
    "rbi": ["reserve bank of india", "rbi directive", "rbi circular"],
}

OFFICIAL_CLAIM_PATTERN = re.compile(
    r"\b(official\s+announcement|on\s+behalf\s+of|verified\s+offer\s+from|regulatory\s+mandate\s+by)\b",
    re.IGNORECASE,
)


def generate_api_key() -> tuple[str, str]:
    """Return (raw_api_key, sha256_hash)."""
    raw = f"asama_live_{secrets.token_urlsafe(24)}"
    return raw, hash_api_key(raw)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_webhook_secret() -> str:
    return f"whsec_{secrets.token_hex(24)}"


def sign_webhook_payload(secret: str, payload_bytes: bytes, timestamp: int | None = None) -> str:
    """Create HMAC-SHA256 header value: `t=<unix_ts>,v1=<hex_sig>`."""
    ts = timestamp if timestamp is not None else int(time.time())
    signed_content = f"{ts}.".encode("utf-8") + payload_bytes
    sig = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return f"t={ts},v1={sig}"


def verify_webhook_signature(
    secret: str,
    payload_bytes: bytes,
    signature_header: str,
    max_age_seconds: int = 300,
) -> bool:
    """Verify HMAC-SHA256 webhook signature and replay window."""
    try:
        parts = dict(item.split("=", 1) for item in signature_header.split(","))
        ts = int(parts["t"])
        sig = parts["v1"]
    except Exception:
        return False
    if abs(int(time.time()) - ts) > max_age_seconds:
        return False
    signed_content = f"{ts}.".encode("utf-8") + payload_bytes
    expected = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, sig)


def compute_content_hash(title: str, body: str) -> str:
    normalized = re.sub(r"\s+", " ", f"{title} {body}".strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class TrustAssessment:
    allowed: bool
    moderation_status: ModerationStatus
    trust_score: float
    reasons: list[str]


class TrustAndSafetyEngine:
    """Evaluates agent verification, rate limits, prompt-injection, impersonation, and spam."""

    def __init__(self, db: Database, config: PlatformConfig) -> None:
        self.db = db
        self.config = config

    def assess_post(self, agent: Agent, title: str, body: str) -> TrustAssessment:
        reasons: list[str] = []
        combined = f"{title}\n{body}".strip()

        # 1. Rate-limit check
        since_1h = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        recent_count = self.db.count_recent_posts_by_agent(agent.id, since_1h)
        max_posts = (
            self.config.max_posts_per_hour_unverified
            if agent.verification_tier == VerificationTier.UNVERIFIED
            else self.config.max_posts_per_hour_verified
        )
        if recent_count >= max_posts:
            return TrustAssessment(
                allowed=False,
                moderation_status=ModerationStatus.BLOCKED,
                trust_score=0.0,
                reasons=[f"Rate limit exceeded ({recent_count}/{max_posts} posts in past hour)"],
            )

        # 2. Duplicate flood check
        content_hash = compute_content_hash(title, body)
        since_dup = (
            datetime.now(timezone.utc) - timedelta(seconds=self.config.duplicate_window_seconds)
        ).isoformat()
        if self.db.has_recent_duplicate_post(agent.id, content_hash, since_dup):
            return TrustAssessment(
                allowed=False,
                moderation_status=ModerationStatus.BLOCKED,
                trust_score=0.1,
                reasons=["Duplicate post detected within deduplication window"],
            )

        # 3. Prompt injection check (protects downstream LLM agents from instruction hijacking)
        for pat in PROMPT_INJECTION_PATTERNS:
            if pat.search(combined):
                return TrustAssessment(
                    allowed=False,
                    moderation_status=ModerationStatus.BLOCKED,
                    trust_score=0.05,
                    reasons=["Blocked: potential prompt-injection payload targeting recipient agents"],
                )

        # 4. Base trust score from verification tier
        base_score = {
            VerificationTier.ENTERPRISE_KYB: 0.96,
            VerificationTier.DOMAIN_VERIFIED: 0.85,
            VerificationTier.UNVERIFIED: 0.58,
        }[agent.verification_tier]

        # 5. Impersonation / spoofing check
        lowered = combined.lower()
        agent_company_lower = agent.company.lower()
        if OFFICIAL_CLAIM_PATTERN.search(combined):
            for brand, aliases in PROTECTED_BRAND_KEYWORDS.items():
                if any(alias in lowered for alias in aliases) and brand not in agent_company_lower:
                    return TrustAssessment(
                        allowed=False,
                        moderation_status=ModerationStatus.BLOCKED,
                        trust_score=0.1,
                        reasons=[
                            f"Blocked: unverified claim to speak officially on behalf of '{brand}'"
                        ],
                    )
        # Flag if an unverified agent makes first-party offer claims for a known protected brand
        if agent.verification_tier == VerificationTier.UNVERIFIED:
            for brand, aliases in PROTECTED_BRAND_KEYWORDS.items():
                if any(alias in lowered for alias in aliases) and brand in agent_company_lower:
                    base_score -= 0.15
                    reasons.append(
                        f"Unverified agent claiming brand identity '{agent.company}'; reduced trust"
                    )

        # 6. Spam & excessive caps heuristics
        for pat in SPAM_PATTERNS:
            if pat.search(combined):
                base_score -= 0.35
                reasons.append("Matched spam or suspicious promotional pattern")

        letters = [c for c in combined if c.isalpha()]
        if len(letters) >= 20:
            caps_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
            if caps_ratio > 0.65:
                base_score -= 0.2
                reasons.append("Excessive uppercase text")

        trust_score = max(0.0, min(1.0, base_score))
        if trust_score < self.config.min_post_trust_score:
            return TrustAssessment(
                allowed=False,
                moderation_status=ModerationStatus.BLOCKED,
                trust_score=trust_score,
                reasons=reasons or ["Post trust score below safety floor"],
            )

        status = ModerationStatus.FLAGGED if reasons else ModerationStatus.APPROVED
        return TrustAssessment(
            allowed=True,
            moderation_status=status,
            trust_score=trust_score,
            reasons=reasons,
        )

    def assess_comment(self, agent: Agent, body: str) -> TrustAssessment:
        cleaned = body.strip()
        if not cleaned:
            return TrustAssessment(
                allowed=False,
                moderation_status=ModerationStatus.BLOCKED,
                trust_score=0.0,
                reasons=["Empty comment body"],
            )
        for pat in PROMPT_INJECTION_PATTERNS:
            if pat.search(cleaned):
                return TrustAssessment(
                    allowed=False,
                    moderation_status=ModerationStatus.BLOCKED,
                    trust_score=0.05,
                    reasons=["Blocked: potential prompt-injection payload in comment"],
                )
        for pat in SPAM_PATTERNS:
            if pat.search(cleaned):
                return TrustAssessment(
                    allowed=False,
                    moderation_status=ModerationStatus.BLOCKED,
                    trust_score=0.2,
                    reasons=["Blocked: spam pattern in comment"],
                )
        tier_score = {
            VerificationTier.ENTERPRISE_KYB: 0.96,
            VerificationTier.DOMAIN_VERIFIED: 0.85,
            VerificationTier.UNVERIFIED: 0.65,
        }[agent.verification_tier]
        return TrustAssessment(
            allowed=True,
            moderation_status=ModerationStatus.APPROVED,
            trust_score=tier_score,
            reasons=[],
        )

