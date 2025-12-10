"""Embedding model wrapper."""

from typing import List
from langchain_openai import OpenAIEmbeddings
from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """
    Wrapper for embedding models.
    
    This class provides a unified interface for different embedding models
    and handles configuration, caching, and error handling.
    Supports both OpenAI and Ollama providers.
    """
    
    def __init__(self, settings: Settings):
        """
        Initialize the embedding model.
        
        Args:
            settings: Application settings
        """
        self.settings = settings
        self.provider = settings.model_provider
        
        if self.provider == "ollama":
            # Use Ollama embeddings
            from langchain_community.embeddings import OllamaEmbeddings
            
            self.model_name = settings.ollama_embedding_model
            logger.info(f"Initializing Ollama embedding model: {self.model_name}")
            
            self._embeddings = OllamaEmbeddings(
                model=self.model_name,
                base_url=settings.ollama_base_url
            )
        else:
            # Use OpenAI embeddings
            self.model_name = settings.embedding_model
            logger.info(f"Initializing OpenAI embedding model: {self.model_name}")
            
            self._embeddings = OpenAIEmbeddings(
                model=self.model_name,
                openai_api_key=settings.openai_api_key
            )
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text.
        
        Args:
            text: Query text to embed
            
        Returns:
            Embedding vector
        """
        try:
            return self._embeddings.embed_query(text)
        except Exception as e:
            logger.error(f"Error embedding query: {e}")
            raise
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple documents.
        
        Args:
            texts: List of document texts to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            return self._embeddings.embed_documents(texts)
        except Exception as e:
            logger.error(f"Error embedding documents: {e}")
            raise
    
    @property
    def embeddings(self):
        """Get the underlying embeddings object."""
        return self._embeddings

