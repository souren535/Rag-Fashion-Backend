"""Answers greetings and off-topic messages without searching the catalogue."""
import re
from typing import Literal

from pydantic import BaseModel

from app.rag.llm import llm

GREETING = re.compile(
    r"^\s*(hi+|hey+|hello+|hlo|namaste|good (morning|afternoon|evening))(\s+there)?[\s!.,]*$", re.I)
HELLO = "Hello! What are you shopping for today?"

RULES = """You guard the chat of RAG Fashion, a clothing and accessories store.
Classify the last message: 'shopping' (products, price, size, stock, outfits, cart, or a
follow-up to those), 'greeting', or 'off_topic'.
For off_topic only, write a reply of at most two sentences: say you are the RAG Fashion
shopping companion and can't help with that, then link it to something to shop for.
Example for weather: "I'm your RAG Fashion shopping companion, so I can't help with weather
updates. But if you're gearing up for the weather, like grabbing a jacket, just tell me!" """


class Intent(BaseModel):
    kind: Literal["shopping", "greeting", "off_topic"]
    reply: str = ""


def small_talk(message: str, history: str = "") -> str | None:
    """Returns a ready reply, or None if this is a shopping question."""
    if GREETING.match(message):
        return HELLO  # no model call needed
    intent = llm.with_structured_output(Intent).invoke(
        [("system", RULES), ("human", f"HISTORY:\n{history}\n\nMESSAGE: {message}")])
    if intent is None or intent.kind == "shopping":
        return None
    if intent.kind == "greeting":
        return HELLO
    return intent.reply or "I can only help with shopping. What are you looking for?"
