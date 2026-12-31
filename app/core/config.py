from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
  model_config = SettingsConfigDict(env_file=".env", extra="ignore")

  database_url : str
  gemini_api_key: str = ""
  gemini_model: str = ""
  embedding_model : str = "gemini-embedding-2"
  embedding_dim: int = 768
  jwt_secret: str
settings = Settings()

