from psycopg.rows import dict_row
from app.core.config import settings
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.postgres import PostgresSaver
from pydantic import BaseModel

from app.core.database import engine
from app.rag.llm import llm
from app.rag.retriever import retrieve
from app.rag.style import STYLE
from psycopg_pool import ConnectionPool
class Plan(BaseModel):
  budget: float
  items: list[str]

class State(TypedDict, total=False):
  request: str
  gender: str | None
  budget: float
  items: list[str]
  index: int
  left: float
  found: dict | None
  picks: list
  answer: str

def plan (s: State):
  p = llm.with_structured_output(Plan).invoke(
    f"Previous items: {s.get('items')}, previous budget: {s.get('budget')}, \n"
    f"New request: {s['request']}\nGive up to 3 clothing items and the total budget in rupees, in JSON format.")
  return {"budget": p.budget, "items": p.items[:3], "left": p.budget,
          "index": 0, "picks": []}

# Subgraph for finding one item
def search(s: State):
  with engine.connect() as db:
    rows = retrieve(db, s['items'][s['index']], s['gender'])
    fits = [r for r in rows if float(r['price']) <= s['left']]
    best = fits[0] if fits else None
    return {
      'found': best and {'id': best['id'], "name": best['name'], "price": float(best['price']),
                         "category": best['category'], "image_url": best['image_url']}
    }
def add(s: State):
  return {"picks": s["picks"] + [s["found"]], "left": s['left'] - s["found"]["price"]}
sub = StateGraph(State)
sub.add_node("search", search)
sub.add_node("add", add)
sub.add_edge(START, "search")
sub.add_conditional_edges("search", lambda s: "add" if s["found"] else END, ["add", END])
sub.add_edge("add", END)
finder = sub.compile()

#Parent Graph
def advance(s: State):
  return {"index": s["index"] + 1}
def more(s: State):
  return "finder" if s['index'] < len(s['items']) else "explain"
def explain(s: State):
  if not s["picks"]:
    return {"answer": "No items found within budget."}
  return {"answer": llm.invoke(
    f"Present this outfit briefly, using only this data: {s['picks']}\n{STYLE}"
  ).text}

graph = StateGraph(State)
graph.add_node("plan", plan)
graph.add_node("finder", finder)
graph.add_node("advance", advance)
graph.add_node("explain", explain)
graph.add_edge(START, "plan")
graph.add_conditional_edges("plan", more, ["finder", "explain"])
graph.add_edge("finder", "advance")
graph.add_conditional_edges("advance", more, ["finder", "explain"])
graph.add_edge("explain", END)
pool = ConnectionPool(
  settings.database_url.replace("postgresql+psycopg://", "postgresql://"),
  kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
  check=ConnectionPool.check_connection
)
server = PostgresSaver(pool)
server.setup()
outfit = graph.compile(checkpointer=server)

