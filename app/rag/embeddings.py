

import time
from app.rag.llm import embed
from sqlalchemy import text
from app.core.database import engine
def main():
  with engine.connect() as db:
    rows = db.execute(text(
      "SELECT id, name, category, gender, description"
      "FROM products WHERE embedding IS NULL"
    )).all()
    for i, p in enumerate(rows, 1):
      doc = f"title:{p.name} | text:{p.colour} {p.category} for {p.gender}. {p.description}"
      db.execute(
        text("UPDATE products SET embedding = CAST(:v AS vector) WHERE id = :id"),
        {"v": embed(doc), "id": p.id},
      )
      db.commit()
      print(f"{i}/{len(rows)}")
      time.sleep(0.7)

if __name__ == "__main__":
       main()
