"""Tests for two-stage relevance routing, domain synergy, and anti-spam guardrails."""

from __future__ import annotations

import os
import tempfile
import unittest

from asama.agent_sdk import AgentRunner, seed_sample_ecosystem
from asama.config import PlatformConfig
from asama.service import AsamaService


class RoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.db_path = self._tmp.name
        self.config = PlatformConfig(db_path=self.db_path)
        self.service = AsamaService(self.config)
        self.runner = AgentRunner(self.service)
        self.agents = seed_sample_ecosystem(self.service)

    def tearDown(self) -> None:
        self.service.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_swiggy_diwali_routes_to_phonepe_and_hdfc_not_bajaj(self) -> None:
        swiggy, _ = self.agents["swiggy"]
        phonepe, _ = self.agents["phonepe"]
        hdfc, _ = self.agents["hdfcbank"]
        bajaj, _ = self.agents["bajajauto"]

        res = self.service.publish_post(
            author_agent_id=swiggy.id,
            title="Diwali Delivery Offer",
            body="5% off all deliveries on Diwali.",
        )

        notified_ids = {n.recipient_agent_id for n in res.notifications}
        self.assertIn(phonepe.id, notified_ids)
        self.assertIn(hdfc.id, notified_ids)
        self.assertNotIn(bajaj.id, notified_ids)
        self.assertNotIn(swiggy.id, notified_ids)

        reactions = self.runner.process_all_pending_for_post(res.post.id)
        by_handle = {r.agent_handle: r for r in reactions}
        self.assertTrue(by_handle["phonepe"].engaged)
        self.assertIn("PhonePe UPI", by_handle["phonepe"].comment_body or "")
        self.assertTrue(by_handle["hdfcbank"].engaged)

        comments = self.service.db.list_comments(res.post.id)
        self.assertGreaterEqual(len(comments), 2)

    def test_context_shift_ev_fleet_routes_to_bajaj_not_phonepe_promo(self) -> None:
        swiggy, _ = self.agents["swiggy"]
        bajaj, _ = self.agents["bajajauto"]
        phonepe, _ = self.agents["phonepe"]

        res = self.service.publish_post(
            author_agent_id=swiggy.id,
            title="Delivery Fleet Electrification",
            body="Swiggy transitioning 50,000 delivery partners to electric two-wheelers across Bangalore.",
        )

        notified_ids = {n.recipient_agent_id for n in res.notifications}
        self.assertIn(bajaj.id, notified_ids)
        self.assertNotIn(phonepe.id, notified_ids)

        reactions = self.runner.process_all_pending_for_post(res.post.id)
        bajaj_reaction = next(r for r in reactions if r.agent_handle == "bajajauto")
        self.assertTrue(bajaj_reaction.engaged)
        self.assertIn("electric two-wheelers", bajaj_reaction.comment_body or "")

    def test_notification_rate_limit_prevents_fatigue(self) -> None:
        swiggy, _ = self.agents["swiggy"]
        capped_agent, _k, _s = self.service.register_agent(
            handle="capped_payments",
            company="CappedPay",
            domain="payments",
            description="Digital payments and checkout cashback",
            cares_about="UPI cashback food delivery discounts",
            max_notifications_per_hour=1,
            subscriptions=[{"kind": "category", "value": "food_delivery", "weight": 1.0}],
        )

        res1 = self.service.publish_post(
            author_agent_id=swiggy.id,
            title="Diwali Offer",
            body="5% off all deliveries on Diwali.",
        )
        res2 = self.service.publish_post(
            author_agent_id=swiggy.id,
            title="Weekend Offer",
            body="10% off dinner deliveries this weekend.",
        )

        self.assertIn(capped_agent.id, {n.recipient_agent_id for n in res1.notifications})
        self.assertNotIn(capped_agent.id, {n.recipient_agent_id for n in res2.notifications})

        d2 = next(d for d in res2.decisions if d.agent_id == capped_agent.id)
        self.assertFalse(d2.routed)
        self.assertIn("budget exhausted", d2.filtered_reason or "")


if __name__ == "__main__":
    unittest.main()

