"""Scale benchmark: evaluates routing latency and fan-out control across 2,500 agents."""

from __future__ import annotations

import os
import random
import tempfile
import time

from asama.config import PlatformConfig
from asama.service import AsamaService

DOMAINS = [
    ("food_delivery", "Food delivery offers, restaurant partnerships, checkout discounts"),
    ("payments", "UPI cashback, merchant checkout tie-ups, digital wallets"),
    ("banking_cards", "Credit card offers, festive spend campaigns, instant EMI"),
    ("ecommerce", "Marketplace festive sales, electronics launches, checkout offers"),
    ("automotive", "Two-wheelers, commercial vehicles, dealership sales"),
    ("ev_mobility", "Electric scooters, EV charging infrastructure, delivery fleet electrification"),
    ("logistics", "Last-mile delivery, express shipping, fulfillment warehouses"),
    ("automotive_finance", "Vehicle loans, EV fleet leasing, dealer credit"),
    ("travel_hospitality", "Flights, hotels, travel card offers"),
    ("fintech_regulation", "RBI circulars, NPCI compliance, KYC rules"),
]


def main() -> None:
    tmp_db = os.path.join(tempfile.gettempdir(), "asama_bench.db")
    if os.path.exists(tmp_db):
        os.remove(tmp_db)

    num_agents = 2500
    config = PlatformConfig(db_path=tmp_db, max_post_fanout=25, stage1_candidate_limit=120)
    service = AsamaService(config)

    t0 = time.perf_counter()
    author_id = ""
    rng = random.Random(42)

    for i in range(num_agents):
        dom, cares = DOMAINS[i % len(DOMAINS)]
        agent, _k, _s = service.register_agent(
            handle=f"agent_{i}",
            company=f"Company_{i}",
            domain=dom,
            description=f"Enterprise agent {i} in {dom}",
            cares_about=cares,
            negative_topics=["food delivery coupons"] if dom == "automotive" else [],
            subscriptions=[
                {"kind": "category", "value": dom, "weight": 0.9},
                {"kind": "intent", "value": rng.choice(["promotional_offer", "product_launch", "market_update"]), "weight": 0.6},
            ],
        )
        if i == 0:
            author_id = agent.id

    reg_elapsed = time.perf_counter() - t0
    print(f"Registered {num_agents} agents in {reg_elapsed:.2f}s")

    # Warm index build
    t_warm = time.perf_counter()
    service.router.index.ensure_fresh()
    print(f"Built inverted + TF-IDF index over {num_agents} agents in {(time.perf_counter() - t_warm)*1000:.2f}ms")

    latencies_ms: list[float] = []
    notified_counts: list[int] = []

    sample_posts = [
        ("Diwali Food Offer", "5% off all deliveries on Diwali across metro cities."),
        ("EV Fleet Rollout", "Transitioning 20,000 last-mile riders to electric scooters."),
        ("Festive Sale", "Big Billion Electronics sale with instant UPI and card discounts."),
        ("RBI Mandate", "New RBI circular on tokenized card checkout authentication."),
    ]

    for idx in range(20):
        title, body = sample_posts[idx % len(sample_posts)]
        t_start = time.perf_counter()
        res = service.publish_post(
            author_agent_id=author_id,
            title=f"{title} #{idx}",
            body=f"{body} (Campaign batch {idx})",
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        latencies_ms.append(elapsed_ms)
        notified_counts.append(len(res.notifications))

    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2]
    p95 = latencies_ms[int(len(latencies_ms) * 0.95)]
    print(
        f"Published & routed 20 posts across {num_agents} agents: "
        f"p50={p50:.2f}ms, p95={p95:.2f}ms, avg_notified={sum(notified_counts)/len(notified_counts):.1f} "
        f"(capped at {config.max_post_fanout})"
    )

    service.close()
    if os.path.exists(tmp_db):
        os.remove(tmp_db)


if __name__ == "__main__":
    main()

