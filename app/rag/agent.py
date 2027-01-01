from langchain.agents import create_agent
from langchain_core.tools import tool
from sqlalchemy import text

from app.core.database import engine
from app.rag.llm import llm
from app.rag.retriever import retrieve

def run(sql, **params):
  with engine.connect() as db:
    return [dict(r) for r in db.execute(text(sql), params).mappings()]

def build_agent(user_id: int, gender: str | None):
  @tool
  def search_products(query: str) -> str:
    """Search the catalogue for products. """
    with engine.connect() as db:
      return str(retrieve(db, query, gender))
  @tool
  def check_stock(product_id: int) -> str:
    """Get live stock by size."""
    return str(run("SELECT size, stock FROM product_variants WHERE product_id = :p", p=product_id))
  @tool
  def compare_products(product_ids: list[int]) -> str:
    """Get details of several products to compare them."""
    return str(run("SELECT id, name, brand, price, colur, description"
                   "FROM products WHERE id = ANY(:ids)", ids=product_ids[:4]))
  @tool
  def add_to_cart(product_id: int, size: str )-> str:
    """Add a product to the cart, only when the user asks."""
    with engine.begin() as db:
      done = db.execute(
        text("""
        INSERT INTO cart_items (user_id, product_id, size)
        SELECT :u, product_id, size FROM product_variants
        WHERE product_id = :p AND size = :s AND stock > 0
        ON CONFLICT DO NOTHING"""),
         {"u": user_id, "p": product_id, "s": size})
    return "Added" if done.rowcount else "Not added out of stock or already in cart"
  return create_agent(llm, [search_products, check_stock, compare_products, add_to_cart],
                      system_prompt="You are a shop assistant. use tools for facts.")
