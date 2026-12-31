"""Load the Kaggle Fashion Product Images dataset into Neon.

uv run python scripts/load_products.py --data-dir data/fashion-dataset --limit 1500
"""
import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import psycopg
from dotenv import load_dotenv

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    brand TEXT,
    gender TEXT,
    master_category TEXT,
    sub_category TEXT,
    category TEXT,
    colour TEXT,
    season TEXT,
    usage TEXT,
    price NUMERIC(10,2) NOT NULL,
    price_is_synthetic BOOLEAN NOT NULL,
    description TEXT NOT NULL,
    image_url TEXT,
    embedding vector(768)
);
-- size and stock are synthetic demo data
CREATE TABLE IF NOT EXISTS product_variants (
    product_id INTEGER REFERENCES products(id) ON DELETE CASCADE,
    size TEXT,
    stock INTEGER NOT NULL,
    PRIMARY KEY (product_id, size)
);
"""


def pick(rows, limit):
    """Take rows category by category, so every category is represented."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["articleType"]].append(row)
    chosen = []
    while len(chosen) < limit and any(groups.values()):
        for group in groups.values():
            if group and len(chosen) < limit:
                chosen.append(group.pop())
    return chosen


def details(data_dir, pid):
    path = data_dir / "styles" / f"{pid}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("data") or {}


def sizes_for(row):
    if row["masterCategory"] == "Footwear":
        return ["6", "7", "8", "9", "10"]
    if row["masterCategory"] == "Apparel":
        return ["S", "M", "L", "XL"]
    return ["Free"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1500)
    args = parser.parse_args()

    load_dotenv(Path(__file__).parent.parent / ".env")
    url = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")
    random.seed(42)

    with open(args.data_dir / "styles.csv", encoding="utf-8") as f:
        # rows with unquoted commas have extra fields: join them back into the name
        rows = []
        for r in csv.DictReader(f):
            extra = r.pop(None, [])
            r["productDisplayName"] = ",".join([r["productDisplayName"] or "", *extra])
            if r["productDisplayName"]:
                rows.append(r)

    images = {}
    if (args.data_dir / "images.csv").exists():
        with open(args.data_dir / "images.csv", encoding="utf-8") as f:
            images = {r["filename"]: r["link"] for r in csv.DictReader(f)}

    products, variants = [], []
    for row in pick(rows, args.limit):
        pid = int(row["id"])
        extra = details(args.data_dir, pid)
        price = extra.get("price")
        raw = ((extra.get("productDescriptors") or {}).get("description") or {}).get("value", "")
        description = " ".join(re.sub(r"<[^>]+>", " ", raw or "").split())
        if not description:
            description = (
                f"{row['productDisplayName']}. {row['baseColour']} {row['articleType']} "
                f"for {row['gender']}, {row['usage']} wear, {row['season']} season."
            )
        link = images.get(f"{pid}.jpg")
        products.append((
            pid, row["productDisplayName"], extra.get("brandName"), row["gender"],
            row["masterCategory"], row["subCategory"], row["articleType"],
            row["baseColour"], row["season"], row["usage"],
            price or random.randrange(299, 4999, 100), not price, description,
            link if link and link.startswith("http") else None,
        ))
        variants += [(pid, size, random.randint(0, 25)) for size in sizes_for(row)]

    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        cur.executemany(
            """INSERT INTO products (id, name, brand, gender, master_category,
                 sub_category, category, colour, season, usage, price,
                 price_is_synthetic, description, image_url)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (id) DO NOTHING""",
            products,
        )
        cur.executemany(
            "INSERT INTO product_variants VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            variants,
        )
        cur.execute("SELECT count(*), count(DISTINCT category) FROM products")
        total, categories = cur.fetchone()
    print(f"Database now has {total} products in {categories} categories.")


if __name__ == "__main__":
    main()
