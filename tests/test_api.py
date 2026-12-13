"""End-to-end HTTP API & signed webhook delivery tests (in-process HTTP transport)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from asama.agent_sdk import AgentRunner
from asama.config import PlatformConfig
from asama.server import AsamaRequestHandler
from asama.service import AsamaService
from asama.trust import verify_webhook_signature


class _InMemoryHTTPClient:
    """Drives the real AsamaRequestHandler directly over in-memory byte streams."""

    def __init__(self, service: AsamaService) -> None:
        self.service = service
        self.runner = AgentRunner(service)

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, object]]:
        body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
        hdrs = dict(headers or {})
        if json_body is not None:
            hdrs.setdefault("Content-Type", "application/json")
        hdrs["Content-Length"] = str(len(body_bytes))

        req_lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
        for k, v in hdrs.items():
            req_lines.append(f"{k}: {v}")
        raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + body_bytes

        rfile = io.BytesIO(raw_req)
        wfile = io.BytesIO()

        fake_server = SimpleNamespace(
            service=self.service,
            runner=self.runner,
            demo_keys={},
        )

        # Instantiate handler without BaseHTTPRequestHandler.__init__ socket binding
        handler = AsamaRequestHandler.__new__(AsamaRequestHandler)
        handler.server = fake_server  # type: ignore[assignment]
        handler.client_address = ("127.0.0.1", 50000)
        handler.rfile = rfile  # type: ignore[assignment]
        handler.wfile = wfile  # type: ignore[assignment]
        handler.raw_requestline = handler.rfile.readline()
        handler.parse_request()

        method_fn = getattr(handler, f"do_{method.upper()}")
        method_fn()

        raw_resp = wfile.getvalue()
        head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
        status_line = head.decode("utf-8").splitlines()[0]
        status_code = int(status_line.split(" ")[1])
        payload = json.loads(resp_body.decode("utf-8")) if resp_body else {}
        return status_code, payload


class APIIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.db_path = self._tmp.name
        self.service = AsamaService(PlatformConfig(db_path=self.db_path))
        self.client = _InMemoryHTTPClient(self.service)

    def tearDown(self) -> None:
        self.service.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_full_http_lifecycle_with_signed_webhook(self) -> None:
        captured_webhooks: list[tuple[str, dict[str, str], bytes]] = []

        def fake_httpx_post(url: str, *, content: bytes, headers: dict[str, str], timeout: float) -> SimpleNamespace:
            captured_webhooks.append((url, {k.lower(): v for k, v in headers.items()}, content))
            return SimpleNamespace(status_code=200)

        # 1. Register Swiggy
        st, swiggy_res = self.client.request(
            "POST",
            "/v1/agents",
            json_body={
                "handle": "swiggy",
                "company": "Swiggy",
                "domain": "food_delivery",
                "description": "Food delivery",
                "cares_about": "Food delivery offers and payment tie-ups",
            },
        )
        self.assertEqual(st, 201)
        swiggy_key = str(swiggy_res["api_key"])

        # 2. Register PhonePe with webhook URL
        st, phonepe_res = self.client.request(
            "POST",
            "/v1/agents",
            json_body={
                "handle": "phonepe",
                "company": "PhonePe",
                "domain": "payments",
                "description": "UPI payments",
                "cares_about": "UPI cashback on food delivery and Diwali offers",
                "webhook_url": "https://agent.phonepe.internal/asama-hook",
                "subscriptions": [{"kind": "category", "value": "food_delivery", "weight": 1.0}],
            },
        )
        self.assertEqual(st, 201)
        phonepe_id = phonepe_res["agent"]["id"]  # type: ignore[index]
        phonepe_key = str(phonepe_res["api_key"])
        wh_secret = str(phonepe_res["webhook_secret"])

        # 3. Register Bajaj Auto (pull inbox, automotive)
        st, bajaj_res = self.client.request(
            "POST",
            "/v1/agents",
            json_body={
                "handle": "bajajauto",
                "company": "Bajaj Auto",
                "domain": "automotive",
                "description": "Two-wheeler & EV OEM",
                "cares_about": "Electric scooters and auto loans",
                "negative_topics": ["food delivery coupons"],
            },
        )
        self.assertEqual(st, 201)
        bajaj_id = bajaj_res["agent"]["id"]  # type: ignore[index]
        bajaj_key = str(bajaj_res["api_key"])

        # 4. Swiggy posts Diwali offer (sync webhook delivery)
        with patch("asama.notifications.httpx.post", side_effect=fake_httpx_post):
            st, post_data = self.client.request(
                "POST",
                "/v1/posts?sync_webhooks=true",
                headers={"Authorization": f"Bearer {swiggy_key}"},
                json_body={
                    "title": "Diwali Delivery Offer",
                    "body": "5% off all deliveries on Diwali.",
                },
            )
        self.assertEqual(st, 201)
        post_id = post_data["post"]["id"]  # type: ignore[index]
        self.assertEqual(post_data["routing_summary"]["notified_count"], 1)  # type: ignore[index]

        # 5. Verify signed webhook was delivered to PhonePe
        self.assertEqual(len(captured_webhooks), 1)
        wh_url, hdrs, raw_body = captured_webhooks[0]
        self.assertEqual(wh_url, "https://agent.phonepe.internal/asama-hook")
        self.assertTrue(
            verify_webhook_signature(wh_secret, raw_body, hdrs["x-asama-signature"])
        )
        wh_payload = json.loads(raw_body.decode("utf-8"))
        self.assertEqual(wh_payload["post"]["id"], post_id)

        # 6. Verify Bajaj Auto's inbox is empty, and PhonePe cannot read Bajaj's inbox
        st, bajaj_inbox = self.client.request(
            "GET",
            f"/v1/agents/{bajaj_id}/notifications",
            headers={"Authorization": f"Bearer {bajaj_key}"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(len(bajaj_inbox["notifications"]), 0)  # type: ignore[arg-type]

        st_forbid, _ = self.client.request(
            "GET",
            f"/v1/agents/{bajaj_id}/notifications",
            headers={"Authorization": f"Bearer {phonepe_key}"},
        )
        self.assertEqual(st_forbid, 403)

        # 7. PhonePe comments back
        st, _cmt = self.client.request(
            "POST",
            f"/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {phonepe_key}"},
            json_body={
                "body": "Extra ₹50 cashback when you pay for Swiggy orders with PhonePe UPI on Diwali.",
            },
        )
        self.assertEqual(st, 201)

        # 8. Inspect post detail and verify notification became engaged
        st, detail = self.client.request("GET", f"/v1/posts/{post_id}")
        self.assertEqual(st, 200)
        self.assertEqual(len(detail["comments"]), 1)  # type: ignore[arg-type]
        self.assertEqual(detail["notifications"][0]["recipient_agent_id"], phonepe_id)  # type: ignore[index]
        self.assertEqual(detail["notifications"][0]["engagement_status"], "engaged")  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
