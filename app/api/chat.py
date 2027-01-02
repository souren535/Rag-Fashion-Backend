import json
from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import Connection, text

from app.api.auth import current_user_id
from app.core.database import get_db
from app.rag.generator import answer, stream_answer
from app.rag.guard import small_talk
from app.rag.retriever import retrieve
from app.rag.rewriter import rewriter

router = APIRouter(prefix="/chat", tags=["chat"])

NOT_FOUND = ("I couldn't find that in our store. "
             "Try a different budget, colour or category.")

class Message(BaseModel):
  role: Literal["user", "assistant"]
  content: str = Field(max_length=2000)

class Question(BaseModel):
  message: str = Field(min_length=1, max_length=500)
  history: list[Message] = Field(default_factory=list, max_length=6)

def prepare(body: Question, user_id: int, db: Connection):
  """Returns (ready_reply, question, products)."""
  history = "\n".join(f"{m.role}: {m.content}" for m in body.history)
  reply = small_talk(body.message, history)
  if reply:
    return reply, body.message, []
  question = rewriter.invoke({"history": history, "question": body.message})
  gender = db.execute(text("SELECT gender FROM users WHERE id = :id"), {"id": user_id}).scalar()
  products = retrieve(db, question, gender)
  return (None if products else NOT_FOUND), question, products

@router.post("")
def chat(body: Question, user_id: int = Depends(current_user_id), db: Connection = Depends(get_db)):
  reply, question, products = prepare(body, user_id, db)
  return {"answer": reply or answer(question, products), "products": products,
          "searched_for": question}

@router.post("/stream")
def chat_stream(body: Question, user_id: int = Depends(current_user_id), db: Connection = Depends(get_db)):
  reply, question, products = prepare(body, user_id, db)

  def line(kind, data):
    return json.dumps({"type": kind, "data": jsonable_encoder(data)}) + "\n"

  def events():
    yield line("products", products)
    if reply:
      yield line("token", reply)
    else:
      try:
        for token in stream_answer(question, products):
          yield line("token", token)
      except Exception:
        yield line("error", "The AI is busy. Please try again.")
    yield line("done", None)

  return StreamingResponse(events(), media_type="application/x-ndjson")
