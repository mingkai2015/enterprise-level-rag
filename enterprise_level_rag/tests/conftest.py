"""Pytest configuration and fixtures."""

import os
import pytest
from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.core.vector_store import VectorStoreManager
from enterprise_rag.core.document_store import DocumentStore
from langchain_core.documents import Document


# Set test environment variables
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "test-key")


@pytest.fixture
def settings():
    """Fixture for application settings."""
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "test-key"),
        chunk_size=500,
        chunk_overlap=50,
        top_k=3,
        chroma_collection_name="test_collection"
    )


@pytest.fixture
def embedding_model(settings):
    """Fixture for embedding model."""
    return EmbeddingModel(settings)


@pytest.fixture
def llm(settings):
    """Fixture for language model."""
    return LanguageModel(settings, temperature=0)


@pytest.fixture
def vector_store(settings, embedding_model):
    """Fixture for vector store."""
    return VectorStoreManager(settings, embedding_model)


@pytest.fixture
def document_store():
    """Fixture for document store."""
    return DocumentStore()


@pytest.fixture
def sample_documents():
    """Fixture for sample documents."""
    return [
        Document(
            page_content="LLM agents use task decomposition to break down complex tasks into smaller steps.",
            metadata={"source": "test1", "category": "technical"}
        ),
        Document(
            page_content="Retrieval-augmented generation combines retrieval with language models for better answers.",
            metadata={"source": "test2", "category": "technical"}
        ),
        Document(
            page_content="Vector databases store embeddings for efficient similarity search.",
            metadata={"source": "test3", "category": "technical"}
        ),
    ]


@pytest.fixture
def sample_texts():
    """Fixture for sample texts."""
    return [
        "Python is a high-level programming language.",
        "Machine learning is a subset of artificial intelligence.",
        "Natural language processing helps computers understand human language.",
    ]


@pytest.fixture
def base_retriever(settings, embedding_model, llm, vector_store):
    """Fixture for base retriever."""
    from enterprise_rag.retrieval.base_retriever import BaseRetriever
    from enterprise_rag.indexing.base_indexer import BaseIndexer
    
    indexer = BaseIndexer(settings, embedding_model, vector_store)
    retriever = BaseRetriever(settings, vector_store)
    retriever.indexer = indexer  # Add indexer for test setup
    
    return retriever

