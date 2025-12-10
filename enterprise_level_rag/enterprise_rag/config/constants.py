"""Application constants."""

# Default models
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_LLM_MODEL = "gpt-3.5-turbo"

# Chunking defaults
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# Retrieval defaults
DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = 0.7

# Query transformation
MULTI_QUERY_COUNT = 5
RAG_FUSION_QUERY_COUNT = 4
DECOMPOSITION_QUERY_COUNT = 3
RRF_K = 60  # Reciprocal Rank Fusion parameter

# Routing
DATASOURCE_OPTIONS = ["general", "technical", "business"]

