from typing import Literal
from fastapi import APIRouter, Depends
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field

from app.api.auth import current_user_id
from app.rag.agent import build_agent, run
from app.rag.guard import small_talk
from app.rag.llm import llm
from app.rag.outfit import outfit

router = APIRouter(prefix="/assistant", tags=["assistant"])

class Router(BaseModel):
   kind: Literal["shopping", "outfit", "other"]

class Ask(BaseModel):
   message: str = Field(min_length=1, max_length=500)
   thread_id: str = Field(default="main", max_length=50)

def shopping(x):
   found = []
   agent = build_agent(x["user_id"], x["gender"], found)
   result = agent.invoke({"messages": [("human", x["message"])]}, {"recursion_limit": 10})
   unique = {p["id"]: p for p in found}
   return {"answer": result["messages"][-1].text, "products": list(unique.values())[:6]}

def build_outfit(x):
   state = outfit.invoke({"request": x["message"], "gender": x["gender"]},
       {"configurable": {"thread_id": f"{x['user_id']}:{x['thread_id']}"}})
   return {"answer": state["answer"], "products": state["picks"]}

branch = RunnableBranch(
   (lambda x: x["kind"] == "outfit", RunnableLambda(build_outfit)),
   (lambda x: x["kind"] == "shopping", RunnableLambda(shopping)),
   RunnableLambda(lambda x: {"answer": small_talk(x["message"]) or "Hello! What are you shopping for today?",
                             "products": []}),
)

@router.post("")
def assistant(body: Ask, user_id: int = Depends(current_user_id)):
   kind = llm.with_structured_output(Router).invoke(body.message).kind
   gender = run("SELECT gender FROM users WHERE id = :i", i=user_id)[0]["gender"]
   return {"route": kind, **branch.invoke(
      {"kind": kind, "message": body.message, "user_id": user_id,
       "gender": gender, "thread_id": body.thread_id})}
