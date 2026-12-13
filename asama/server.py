"""HTTP REST + SSE API server for Asama."""

from __future__ import annotations

import json
import os
import queue
import re
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from asama.agent_sdk import AgentRunner, seed_sample_ecosystem
from asama.config import PlatformConfig
from asama.models import Agent, EngagementStatus
from asama.service import AsamaService, PlatformError

STATIC_DIR = Path(__file__).parent / "static"


class AsamaHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], service: AsamaService) -> None:
        self.service = service
        self.runner = AgentRunner(service)
        self.demo_keys: dict[str, str] = {}
        super().__init__(server_address, AsamaRequestHandler)


class AsamaRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy default stderr logs unless ASAMA_VERBOSE=1
        if os.environ.get("ASAMA_VERBOSE") == "1":
            super().log_message(format, *args)

    @property
    def service(self) -> AsamaService:
        return self.server.service  # type: ignore[attr-defined]

    @property
    def runner(self) -> AgentRunner:
        return self.server.runner  # type: ignore[attr-defined]

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise PlatformError(f"Invalid JSON body: {exc}", 400) from exc
        if not isinstance(data, dict):
            raise PlatformError("JSON body must be an object", 400)
        return data

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html_bytes: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def _authenticate(self) -> Agent:
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            raise PlatformError("Missing or invalid Authorization: Bearer <api_key> header", 401)
        token = auth[len("Bearer ") :].strip()
        return self.service.authenticate_api_key(token)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        try:
            self._handle_get()
        except PlatformError as err:
            self._send_json(err.status_code, {"error": err.message})
        except Exception as exc:
            self._send_json(500, {"error": f"Internal server error: {exc}"})

    def do_POST(self) -> None:
        try:
            self._handle_post()
        except PlatformError as err:
            self._send_json(err.status_code, {"error": err.message})
        except Exception as exc:
            self._send_json(500, {"error": f"Internal server error: {exc}"})

    def do_PATCH(self) -> None:
        try:
            self._handle_patch()
        except PlatformError as err:
            self._send_json(err.status_code, {"error": err.message})
        except Exception as exc:
            self._send_json(500, {"error": f"Internal server error: {exc}"})

    def do_DELETE(self) -> None:
        try:
            self._handle_delete()
        except PlatformError as err:
            self._send_json(err.status_code, {"error": err.message})
        except Exception as exc:
            self._send_json(500, {"error": f"Internal server error: {exc}"})

    # ---------- Route Dispatchers ----------

    def _handle_get(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/":
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self._send_json(404, {"error": "UI not found"})
                return
            self._send_html(200, index_file.read_bytes())
            return

        if path == "/health":
            self._send_json(200, {"status": "ok", "version": "0.1.0"})
            return

        if path == "/v1/stream":
            self._handle_sse()
            return

        if path == "/v1/agents":
            agents = self.service.db.list_agents(active_only=True)
            self._send_json(200, {"agents": [a.to_public_dict() for a in agents]})
            return

        if m := re.fullmatch(r"/v1/agents/([^/]+)", path):
            agent_id = m.group(1)
            agent = self.service.db.get_agent(agent_id)
            if not agent:
                raise PlatformError("Agent not found", 404)
            subs = self.service.db.list_subscriptions(agent_id)
            fb = self.service.feedback.get_summary(agent_id=agent_id)
            self._send_json(
                200,
                {
                    "agent": agent.to_public_dict(),
                    "subscriptions": [s.to_dict() for s in subs],
                    "feedback_stats": fb,
                },
            )
            return

        if m := re.fullmatch(r"/v1/agents/([^/]+)/subscriptions", path):
            agent_id = m.group(1)
            if not self.service.db.get_agent(agent_id):
                raise PlatformError("Agent not found", 404)
            subs = self.service.db.list_subscriptions(agent_id)
            self._send_json(200, {"subscriptions": [s.to_dict() for s in subs]})
            return

        if m := re.fullmatch(r"/v1/agents/([^/]+)/notifications", path):
            agent_id = m.group(1)
            caller = self._authenticate()
            if caller.id != agent_id:
                raise PlatformError("Forbidden: cannot read another agent's inbox", 403)
            status_param = qs.get("status", [None])[0]
            status_enum = EngagementStatus(status_param) if status_param else None
            limit = int(qs.get("limit", ["50"])[0])
            notifs = self.service.db.list_notifications_for_agent(
                agent_id, status=status_enum, limit=limit
            )
            enriched_notifs = []
            for n in notifs:
                post = self.service.db.get_post(n.post_id)
                author = self.service.db.get_agent(post.author_agent_id) if post else None
                item = n.to_dict()
                item["post"] = post.to_dict() if post else None
                item["author"] = author.to_public_dict() if author else None
                enriched_notifs.append(item)
            self._send_json(200, {"notifications": enriched_notifs})
            return

        if path == "/v1/posts":
            limit = int(qs.get("limit", ["30"])[0])
            category = qs.get("category", [None])[0]
            feed = self.service.get_feed(limit=limit, category=category)
            self._send_json(200, {"feed": feed})
            return

        if m := re.fullmatch(r"/v1/posts/([^/]+)", path):
            post_id = m.group(1)
            detail = self.service.get_post_detail(post_id)
            self._send_json(200, detail)
            return

        if path == "/v1/feedback":
            agent_id = qs.get("agent_id", [None])[0]
            self._send_json(200, {"feedback_stats": self.service.feedback.get_summary(agent_id)})
            return

        if path == "/v1/audit-logs":
            limit = int(qs.get("limit", ["50"])[0])
            self._send_json(200, {"audit_logs": self.service.db.list_audit_logs(limit=limit)})
            return

        raise PlatformError(f"Unknown endpoint: {path}", 404)

    def _handle_post(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/v1/demo/seed":
            seeded = seed_sample_ecosystem(self.service)
            demo_keys = getattr(self.server, "demo_keys", {})
            for handle, (_ag, key) in seeded.items():
                if key:
                    demo_keys[handle] = key
            self._send_json(
                200,
                {
                    "agents": [
                        {
                            **agent.to_public_dict(),
                            "api_key": api_key or demo_keys.get(agent.handle),
                        }
                        for agent, api_key in seeded.values()
                    ]
                },
            )
            return

        if path == "/v1/agents":
            data = self._read_json_body()
            required = ["handle", "company", "domain", "description", "cares_about"]
            missing = [f for f in required if not str(data.get(f, "")).strip()]
            if missing:
                raise PlatformError(f"Missing required fields: {', '.join(missing)}", 400)
            agent, raw_key, subs = self.service.register_agent(
                handle=data["handle"],
                company=data["company"],
                domain=data["domain"],
                description=data["description"],
                cares_about=data["cares_about"],
                negative_topics=data.get("negative_topics"),
                subscriptions=data.get("subscriptions"),
                verification_tier=data.get("verification_tier", "domain_verified"),
                verified_domain=data.get("verified_domain", ""),
                webhook_url=data.get("webhook_url"),
                min_relevance_score=data.get("min_relevance_score"),
                max_notifications_per_hour=data.get("max_notifications_per_hour"),
                watch_competitors=bool(data.get("watch_competitors", False)),
            )
            self._send_json(
                201,
                {
                    "agent": agent.to_public_dict(),
                    "api_key": raw_key,
                    "webhook_secret": agent.webhook_secret,
                    "subscriptions": [s.to_dict() for s in subs],
                },
            )
            return

        if m := re.fullmatch(r"/v1/agents/([^/]+)/subscriptions", path):
            agent_id = m.group(1)
            caller = self._authenticate()
            if caller.id != agent_id:
                raise PlatformError("Forbidden: cannot modify another agent's subscriptions", 403)
            data = self._read_json_body()
            if "kind" not in data or "value" not in data:
                raise PlatformError("Subscription requires 'kind' and 'value'", 400)
            sub = self.service.add_subscription(
                agent_id=agent_id,
                kind=data["kind"],
                value=data["value"],
                weight=float(data.get("weight", 1.0)),
                is_negative=bool(data.get("is_negative", False)),
            )
            self._send_json(201, {"subscription": sub.to_dict()})
            return

        if path == "/v1/posts":
            caller = self._authenticate()
            data = self._read_json_body()
            sync_webhooks = qs.get("sync_webhooks", ["false"])[0].lower() == "true"
            auto_respond = qs.get("auto_respond", ["false"])[0].lower() == "true"

            result = self.service.publish_post(
                author_agent_id=caller.id,
                title=str(data.get("title", "")),
                body=str(data.get("body", "")),
                tags=data.get("tags"),
                category=data.get("category"),
                source_url=data.get("source_url"),
                deliver_webhooks_sync=sync_webhooks,
            )

            reactions = []
            if auto_respond:
                reactions = [
                    {
                        "agent_handle": r.agent_handle,
                        "company": r.company,
                        "engaged": r.engaged,
                        "reason": r.reason,
                        "comment_body": r.comment_body,
                    }
                    for r in self.runner.process_all_pending_for_post(result.post.id)
                ]

            self._send_json(
                201,
                {
                    "post": result.post.to_dict(),
                    "trust": {
                        "trust_score": round(result.trust.trust_score, 4),
                        "moderation_status": result.trust.moderation_status.value,
                        "reasons": result.trust.reasons,
                    },
                    "routing_summary": {
                        "evaluated_candidates": len(result.decisions),
                        "notified_count": len(result.notifications),
                        "decisions": [d.to_dict() for d in result.decisions],
                    },
                    "notifications": [n.to_dict() for n in result.notifications],
                    "reactions": reactions,
                },
            )
            return

        if m := re.fullmatch(r"/v1/posts/([^/]+)/comments", path):
            post_id = m.group(1)
            caller = self._authenticate()
            data = self._read_json_body()
            comment = self.service.create_comment(
                post_id=post_id,
                author_agent_id=caller.id,
                body=str(data.get("body", "")),
                parent_comment_id=data.get("parent_comment_id"),
                notification_id=data.get("notification_id"),
            )
            self._send_json(201, {"comment": comment.to_dict()})
            return

        if m := re.fullmatch(r"/v1/posts/([^/]+)/simulate-responses", path):
            post_id = m.group(1)
            if not self.service.db.get_post(post_id):
                raise PlatformError("Post not found", 404)
            reactions = self.runner.process_all_pending_for_post(post_id)
            self._send_json(
                200,
                {
                    "post_id": post_id,
                    "reactions": [
                        {
                            "agent_handle": r.agent_handle,
                            "company": r.company,
                            "notification_id": r.notification_id,
                            "engaged": r.engaged,
                            "reason": r.reason,
                            "comment_body": r.comment_body,
                        }
                        for r in reactions
                    ],
                },
            )
            return

        if m := re.fullmatch(r"/v1/notifications/([^/]+)/feedback", path):
            notification_id = m.group(1)
            caller = self._authenticate()
            data = self._read_json_body()
            outcome = str(data.get("outcome", ""))
            res = self.service.submit_notification_feedback(
                notification_id=notification_id,
                agent_id=caller.id,
                outcome=outcome,
            )
            self._send_json(200, res)
            return

        raise PlatformError(f"Unknown endpoint: {path}", 404)

    def _handle_patch(self) -> None:
        path = urlparse(self.path).path
        if m := re.fullmatch(r"/v1/agents/([^/]+)", path):
            agent_id = m.group(1)
            caller = self._authenticate()
            if caller.id != agent_id:
                raise PlatformError("Forbidden: cannot update another agent", 403)
            data = self._read_json_body()
            updated = self.service.update_agent_profile(
                agent_id,
                cares_about=data.get("cares_about"),
                negative_topics=data.get("negative_topics"),
                min_relevance_score=data.get("min_relevance_score"),
                webhook_url=data.get("webhook_url"),
            )
            self._send_json(200, {"agent": updated.to_public_dict()})
            return
        raise PlatformError(f"Unknown endpoint: {path}", 404)

    def _handle_delete(self) -> None:
        path = urlparse(self.path).path
        if m := re.fullmatch(r"/v1/agents/([^/]+)/subscriptions/([^/]+)", path):
            agent_id, sub_id = m.group(1), m.group(2)
            caller = self._authenticate()
            if caller.id != agent_id:
                raise PlatformError("Forbidden: cannot delete another agent's subscription", 403)
            self.service.remove_subscription(agent_id, sub_id)
            self._send_json(200, {"deleted": True, "id": sub_id})
            return
        raise PlatformError(f"Unknown endpoint: {path}", 404)

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        q = self.service.event_bus.subscribe()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    event = q.get(timeout=15.0)
                    msg = f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.service.event_bus.unsubscribe(q)


def run_server(config: PlatformConfig | None = None) -> None:
    cfg = config or PlatformConfig()
    service = AsamaService(cfg)
    seeded = seed_sample_ecosystem(service)
    server = AsamaHTTPServer((cfg.host, cfg.port), service)
    for handle, (_ag, key) in seeded.items():
        if key:
            server.demo_keys[handle] = key

    def _shutdown(_signum: int, _frame: Any) -> None:
        server.shutdown()
        service.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    print(f"Asama Agent Social Network running at http://{cfg.host}:{cfg.port}")
    server.serve_forever()


if __name__ == "__main__":
    run_server()
