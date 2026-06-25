import os

# LM Studio Server Endpoint
# The base address is http://127.0.0.1:1234. For OpenAI client compatibility, we use http://127.0.0.1:1234/v1
LM_STUDIO_BASE_URL = "http://127.0.0.1:1234/v1"

# Models (as loaded by LM Studio)
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"
DEFAULT_LLM_MODEL = "qwen2.5-coder-14b-instruct-mlx"
DEEPSEEK_LLM_MODEL = "deepseek-r1-distill-qwen-32b-mlx"

# Knowledge base source directory
BOOKS_DIR = "/Users/mingfeicao/Books/"

# Chroma database persistence directory
CHROMA_DB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "chroma_db"))

# Text splitter parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
