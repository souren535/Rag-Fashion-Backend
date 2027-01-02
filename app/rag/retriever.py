from typing import Literal
from langchain_core.runnables import RunnableParallel, RunnableLambda
from pydantic import BaseModel
from sqlalchemy import Connection, text
from app.rag.llm import embed, llm

Category = Literal["Shirts", "Tshirts", "Jeans", "Trousers", "Track Pants", "Shorts",
                   "Jackets", "Sweatshirts", "Dresses", "Tops", "Kurtas", "Casual Shoes",
                   "Sports Shoes", "Formal Shoes", "Watches", "Handbags"]

class Filters(BaseModel):
  categories: list[Category] | None = None
  max_price: float | None = None
  size: str | None = None
  gender: Literal["Men", "Women"] | None = None
def extract_filter(question: str) -> Filters:
  return llm.with_structured_output(Filters).invoke([
    ("system", "Extract only the shopping filters the user states. Use null otherwise. "
               "Set categories when the user names a kind of product; 'shoes' means all shoe categories."),
    ("human", question),
  ]) or Filters()

SEARCH = text("""
WITH filtered AS (
    SELECT * FROM products p
    WHERE (CAST(:price AS numeric) IS NULL OR p.price <= :price)
      AND (CAST(:categories AS text[]) IS NULL OR p.category = ANY(CAST(:categories AS text[])))
      AND (CAST(:gender AS text) IS NULL OR p.gender IN (:gender, 'Unisex'))
      AND (CAST(:size AS text) IS NULL OR EXISTS (
            SELECT 1 FROM product_variants v WHERE v.product_id = p.id
              AND v.size = upper(:size) AND v.stock > 0))
),
semantic AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> CAST(:v AS vector)) AS r
    FROM filtered WHERE embedding IS NOT NULL
    ORDER BY r LIMIT 20
),
keyword AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank(doc, query) DESC) AS r
    FROM (SELECT id, to_tsvector('english',
              concat_ws(' ', name, brand, category, colour)) AS doc FROM filtered) d,
         (SELECT NULLIF(replace(plainto_tsquery('english', :q)::text, '&', '|'),
              '')::tsquery AS query) k
    WHERE doc @@ query
    ORDER BY r LIMIT 20
),
scores AS (
    SELECT id, SUM(1.0 / (60 + r)) AS score
    FROM (SELECT * FROM semantic UNION ALL SELECT * FROM keyword) x
    GROUP BY id
)
SELECT p.id, p.name, p.brand, p.category, p.colour, p.price,
       p.description, p.image_url,
       (SELECT string_agg(size, ', ') FROM product_variants v
         WHERE v.product_id = p.id AND v.stock > 0) AS sizes_in_stock
FROM scores s JOIN products p USING (id)
ORDER BY s.score DESC LIMIT 5
""")

prepare = RunnableParallel(
  filters = RunnableLambda(extract_filter),
  vector = RunnableLambda(lambda q: embed(f"task: search result | query: {q}"))
)
def retrieve(db: Connection, question: str, user_genter: str | None):
  ready = prepare.invoke(question)
  f = ready['filters']
  params = {
    "q": question,
    "categories": f.categories or None,
    "price": f.max_price,
    "size": f.size,
    "gender": f.gender or user_genter,
    "v": ready['vector'],
  }
  rows = db.execute(SEARCH, params).mappings().all()
  # Nothing in budget: show the same kind of product above it, never something unrelated
  if not rows and f.categories and f.max_price:
    rows = db.execute(SEARCH, {**params, "price": None}).mappings().all()
    rows = sorted(rows, key=lambda r: r["price"])
  return rows

