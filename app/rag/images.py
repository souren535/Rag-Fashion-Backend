from httpcore import __name
from urllib.request import urlopen

from google import genai
from google.genai import types
from sqlalchemy import text

from app.core.config import settings
from app.core.database import engine

client = genai.Client(api_key=settings.GENAI_API_KEY,)
def embed_image(data: bytes, mime: str = "image/jpeg") -> str:
  result = client.models.embed_content(
    model=settings.embedding_model,
    contents=types.Part.from_bytes(data=data, mime_type=mime),
    config=types.EmbedContentConfig(output_dimensionality=768),
  )
  return str(result.embeddings[0].vector)
if __name__ == "__main__":
  with engine.connect() as db:
    rows = db.execute(
      text("SELECT id , name, image_url FROM products WHERE image_url IS NOT NULL AND image_embedding IS NULL LIMIT 1000")
    ).all()
    for p in rows:
      try:
        vector = embed_image(urlopen(p.image_url, timeout=20).read())
        db.execute(text("UPDATE products SET image_embedding = "
                        "CAST(:v AS vector) WHERE id = :i"), {"v": vector, "i": p.id})
        db.commit()
      except Exception as e:
        print(f"Failed to embed image for product {p.id}: {e}")
