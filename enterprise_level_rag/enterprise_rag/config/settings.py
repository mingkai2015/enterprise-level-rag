"""Application settings and configuration management."""

from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # Model Provider Configuration
    model_provider: str = "openai"  # "openai" or "ollama"
    
    # OpenAI Configuration
    openai_api_key: str = ""

    # Ollama Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen:latest"
    ollama_embedding_model: str = "nomic-embed-text"

    # LangSmith Configuration
    langchain_tracing_v2: str = "false"
    langchain_endpoint: str = "https://api.smith.langchain.com"
    langchain_api_key: str = ""
    langchain_project: str = "enterprise-rag"

    # Model Configuration
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-3.5-turbo"
    llm_temperature: float = 0.0

    # Vector Store Configuration
    chroma_persist_directory: str = "./data/vector_stores"
    chroma_collection_name: str = "enterprise_rag"

    # Chunking Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval Configuration
    top_k: int = 5
    similarity_threshold: float = 0.7

    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True

    # Logging
    log_level: str = "INFO"

    def validate_api_keys(self) -> bool:
        """Validate that required API keys are set."""
        if self.model_provider == "ollama":
            return True  # Ollama doesn't need API keys
        return bool(self.openai_api_key)

