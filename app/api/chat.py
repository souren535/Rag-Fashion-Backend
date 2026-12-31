from typing import Literal
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import Connection, text

from app.api.auth import current_user_id
from app.core.database import get_db
from app.rag.generator import answer
from app.rag.retriever import retrieve
from app.rag.rewriter import rewriter
import json
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from app.rag.generator import stream_answer

router = APIRouter(prefix="/chat", tags=["chat"])

class Message(BaseModel):
  role: Literal["user", "assistant"]
  content: str = Field(max_length=2000)
class Question(BaseModel):
  message: str = Field(min_length=1, max_length=500)
  history: list[Message] = Field(default_factory=list, max_length=6)

@router.post("")
def chat(body: Question, user_id: int = Depends(current_user_id), db: Connection = Depends(get_db)):
     gender = db.execute(
      text("SELECT gender FROM users WHERE id = :id"),
      {"id": user_id}
     ).scalar()
     history = "\n".join(f"{m.role}: {m.content}" for m in body.history)
     question = rewriter.invoke({"history": history, "question": body.message})

     products = retrieve(db, question, gender)
     if not products:
         return {"answer": "I couldn't find a matching product.", "products": []}
     return {"answer": answer(question, products), "products": products,
             "searched_for": question}

@router.post("/stream")
def chat_stream(body: Question, user_id: int = Depends(current_user_id), db: Connection = Depends(get_db)):
  gender = db.execute(text("SELECT gender FROM users WHERE id = :id"), {"id" : user_id, }).scalar()
  history = "\n".join(f"{m.role}: {m.content}" for m in body.history)
  question = rewriter.invoke({"history": history, "question": body.message})
  products = retrieve(db, question, gender)

  def line(kind, data):
    return json.dumps({"type": kind, "data": jsonable_encoder(data)}) + "\n"
  def events():
    yield line("products", products)
    if not products:
      yield line("token", "I could't find a matching product.")
    else:
        try:
          for token in stream_answer(question, products):
            yield line("token", token)
        except Exception:
          yield line("error", "The AI is busy. Please try again.")
    yield line("done", None)
  return StreamingResponse(events(), media_type="application/x-ndjson")

