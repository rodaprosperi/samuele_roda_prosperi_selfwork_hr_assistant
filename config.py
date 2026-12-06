import os
from dotenv import load_dotenv

load_dotenv()

DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", "resumes")
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "CVs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
CONTEXT_LINES = int(os.getenv("CONTEXT_LINES", "10"))
N_RESULTS = int(os.getenv("N_RESULTS", "2"))