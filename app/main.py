from app.api import products, auth, chat
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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
