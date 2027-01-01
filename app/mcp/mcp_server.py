from httpcore import __name
from app.rag.agent import run
from fastmcp import FastMCP
mcp = FastMCP("rag-fashion")

@mcp.tool()
def search_catalog(keyword: str, max_price:float = 100000) -> list[dict]:
  """Search fashion products by name and price"""
  rows = run(
    "SELECT id, name, price FROM products WHERE name ILIKE :q "
    "AND price <= :m LIMIT 10", q=f"%{keyword}%", m=max_price
  )
  return [{**r, "price": float(r["price"])} for r in rows]

if __name__ == "__main__":
  mcp.run()
