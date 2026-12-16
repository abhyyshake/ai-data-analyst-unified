# benchmarks/generate_complex_data.py
"""Generate a complex 3-table relational e-commerce dataset for stress-testing Maya:
  - customers.csv (500 rows): demographics, bimodal spend, churn label, missing values
  - products.csv  (100 rows): catalog, unit/cost prices, margin, ratings
  - orders.csv    (2,000 rows): mixed date formats, duplicate order_ids, negative revenue, outlier prices

Usage:
    .venv/bin/python benchmarks/generate_complex_data.py [output_dir]
"""

from __future__ import annotations

import csv
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path


def generate_complex_dataset(out_dir: Path, seed: int = 42) -> list[Path]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = ["North", "South", "East", "West", "Central"]
    segments = ["Consumer", "Corporate", "SMB", "Enterprise"]
    payments = ["Credit Card", "PayPal", "Bank Transfer", "Cash", None]
    categories = ["Electronics", "Apparel", "Home", "Sports", "Books", "Toys"]
    products = [
        (f"P{i:04d}", rng.choice(categories), round(rng.uniform(5, 2000), 2), round(rng.uniform(0.05, 0.55), 2))
        for i in range(1, 101)
    ]
    start_date = datetime(2022, 1, 1)

    def rnd_date(fmt: str = "%Y-%m-%d", noise_days: int = 730) -> str:
        d = start_date + timedelta(days=rng.randint(0, noise_days))
        if fmt == "mixed":
            fmt = rng.choice(["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y"])
        return d.strftime(fmt)

    cust_path = out_dir / "customers.csv"
    with open(cust_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["customer_id", "age", "gender", "region", "segment", "tenure_months", "annual_spend", "support_calls", "satisfaction_score", "churn"])
        for i in range(1, 501):
            age = rng.randint(18, 75) if rng.random() > 0.03 else None
            gender = rng.choice(["M", "F", "Other", None])
            region = rng.choice(regions)
            seg = rng.choice(segments)
            tenure = rng.randint(1, 84)
            spend = round(rng.gauss(12000, 4000) if rng.random() > 0.35 else rng.gauss(2500, 800), 2)
            spend = max(100.0, spend) if rng.random() >= 0.04 else None
            calls = rng.randint(0, 15) if rng.random() > 0.05 else None
            score = round(rng.uniform(1, 5), 1) if rng.random() > 0.08 else None
            base_churn = 0.10 + (0.30 if score and score < 2.5 else 0.0) + (0.20 if calls and calls > 8 else 0.0) + (0.15 if tenure < 6 else 0.0)
            churn = 1 if rng.random() < base_churn else 0
            w.writerow([f"C{i:05d}", age, gender, region, seg, tenure, spend, calls, score, churn])

    prod_path = out_dir / "products.csv"
    with open(prod_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "product_name", "category", "unit_price", "cost_price", "margin", "weight_kg", "in_stock", "rating"])
        for pid, cat, price, margin in products:
            cost = round(price * (1 - margin), 2)
            weight = round(rng.uniform(0.1, 15), 2) if rng.random() > 0.06 else None
            rating = round(rng.uniform(1, 5), 1) if rng.random() > 0.10 else None
            w.writerow([pid, f"{cat} Item {pid}", cat, price, cost, round(margin, 3), weight, rng.choice([1, 1, 1, 0]), rating])

    ord_path = out_dir / "orders.csv"
    with open(ord_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order_id", "customer_id", "product_id", "order_date", "ship_date", "quantity", "unit_price", "discount", "revenue", "payment_method", "returned"])
        order_ids: list[str] = []
        for i in range(1, 2001):
            if rng.random() < 0.03 and order_ids:
                oid = rng.choice(order_ids)
            else:
                oid = f"ORD{i:06d}"
                order_ids.append(oid)
            cid = f"C{rng.randint(1, 500):05d}"
            pid, _, base_price, _ = rng.choice(products)
            odate = rnd_date("mixed")
            sdate = rnd_date() if rng.random() > 0.03 else None
            qty = rng.randint(1, 20)
            price = base_price if rng.random() > 0.02 else base_price * rng.uniform(8, 25)
            disc_raw = rng.choice([0, 0, 0, 0.05, 0.10, 0.15, 0.20, 0.25, None])
            disc = round(disc_raw, 2) if (disc_raw is not None and rng.random() > 0.04) else None
            rev = round(qty * price * (1 - (disc or 0.0)), 2)
            if rng.random() < 0.05:
                rev = -rev
            w.writerow([oid, cid, pid, odate, sdate, qty, round(price, 2), disc, rev, rng.choice(payments), 1 if rng.random() < 0.08 else 0])

    return [cust_path, prod_path, ord_path]


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("workspaces/complex_fixture")
    paths = generate_complex_dataset(target)
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size // 1024} KB)")
