from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from dotenv import load_dotenv
from app.api import products, auth, chat
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
set_llm_cache(InMemoryCache(maxsize=500))
app = FastAPI(title="RAG Fashion API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(products.router)
app.include_router(auth.router)
app.include_router(chat.router)
@app.get("/health")
def health():
    return {"status": "ok"}
