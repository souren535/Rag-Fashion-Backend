from sqlalchemy import create_engine
from app.core.config import settings

url = settings.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
engine = create_engine(url, pool_pre_ping=True)

def get_db():
  with engine.connect() as conn:
    yield conn
