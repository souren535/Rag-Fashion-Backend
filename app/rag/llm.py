from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from app.core.config import settings

llm = ChatGoogleGenerativeAI(
  model = settings.gemini_model,
  google_api_key =settings.gemini_api_key
)
embeddings = GoogleGenerativeAIEmbeddings(
  model = settings.embedding_model,
  google_api_key=settings.gemini_api_key,
  output_dimensionality=settings.embedding_dim
)

def embed(text: str) -> str:
  return str(embeddings.embed_query(text))
