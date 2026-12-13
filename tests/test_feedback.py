"""Tests for the online feedback loop learning from comments and dismissals."""

from __future__ import annotations

import os
import tempfile
import unittest

from asama.config import PlatformConfig
from asama.service import AsamaService


class FeedbackLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.db_path = self._tmp.name
        self.service = AsamaService(PlatformConfig(db_path=self.db_path))

    def tearDown(self) -> None:
        self.service.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_positive_and_negative_feedback_shifts_routing_score(self) -> None:
        swiggy, _k1, _s1 = self.service.register_agent(
            handle="swiggy_fb",
            company="Swiggy",
            domain="food_delivery",
            description="Food delivery",
            cares_about="food delivery offers",
        )
        engaged_pay, _k2, _s2 = self.service.register_agent(
            handle="engaged_pay",
            company="EngagedPay",
            domain="payments",
            description="Payments",
            cares_about="UPI cashback on food delivery offers",
            subscriptions=[{"kind": "category", "value": "food_delivery", "weight": 0.8}],
        )
        dismissing_pay, _k3, _s3 = self.service.register_agent(
            handle="dismissing_pay",
            company="DismissPay",
            domain="payments",
            description="Payments",
            cares_about="UPI cashback on food delivery offers",
            subscriptions=[{"kind": "category", "value": "food_delivery", "weight": 0.8}],
        )

        # Simulate 5 interactions: engaged_pay comments every time; dismissing_pay dismisses every time
        for i in range(5):
            res = self.service.publish_post(
                author_agent_id=swiggy.id,
                title=f"Diwali Deal #{i}",
                body=f"5% off food deliveries for Diwali batch {i}.",
            )
            notif_eng = next(n for n in res.notifications if n.recipient_agent_id == engaged_pay.id)
            notif_dis = next(n for n in res.notifications if n.recipient_agent_id == dismissing_pay.id)

            self.service.create_comment(
                post_id=res.post.id,
                author_agent_id=engaged_pay.id,
                body=f"Cashback tie-in #{i}!",
                notification_id=notif_eng.id,
            )
            self.service.submit_notification_feedback(
                notification_id=notif_dis.id,
                agent_id=dismissing_pay.id,
                outcome="dismissed",
            )

        boost_eng = self.service.db.get_feedback_boost(
            engaged_pay.id, "food_delivery", "promotional_offer", swiggy.id
        )
        boost_dis = self.service.db.get_feedback_boost(
            dismissing_pay.id, "food_delivery", "promotional_offer", swiggy.id
        )
        self.assertGreater(boost_eng, 0.0)
        self.assertLess(boost_dis, 0.0)

        # Verify on a 6th post that engaged_pay now outscores dismissing_pay due to learned boost
        res6 = self.service.publish_post(
            author_agent_id=swiggy.id,
            title="Diwali Deal Final",
            body="5% off food deliveries on Diwali.",
        )
        d_eng = next(d for d in res6.decisions if d.agent_id == engaged_pay.id)
        d_dis = next(d for d in res6.decisions if d.agent_id == dismissing_pay.id)
        self.assertGreater(d_eng.score, d_dis.score)
        self.assertGreater(d_eng.breakdown.feedback_boost, d_dis.breakdown.feedback_boost)


if __name__ == "__main__":
    unittest.main()

