"""Unit tests for core components."""

import pytest
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.core.vector_store import VectorStoreManager
from enterprise_rag.core.document_store import DocumentStore


class TestEmbeddingModel:
    """Test EmbeddingModel class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api"),
        reason="Skipping API tests"
    ) if hasattr(pytest, 'config') else pytest.mark.skip
    def test_embed_query(self, embedding_model):
        """Test query embedding."""
        text = "What is task decomposition?"
        embedding = embedding_model.embed_query(text)
        
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert all(isinstance(x, float) for x in embedding)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_embed_documents(self, embedding_model):
        """Test document embedding."""
        texts = ["Document 1", "Document 2"]
        embeddings = embedding_model.embed_documents(texts)
        
        assert isinstance(embeddings, list)
        assert len(embeddings) == 2
        assert all(isinstance(emb, list) for emb in embeddings)


class TestLanguageModel:
    """Test LanguageModel class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_invoke_with_prompt(self, llm):
        """Test LLM invocation."""
        response = llm.invoke_with_prompt("Say hello")
        
        assert isinstance(response, str)
        assert len(response) > 0


class TestVectorStoreManager:
    """Test VectorStoreManager class."""
    
    def test_initialize_empty(self, vector_store):
        """Test initializing empty vector store."""
        vector_store.initialize()
        assert vector_store._vectorstore is not None
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_initialize_with_documents(self, vector_store, sample_documents):
        """Test initializing vector store with documents."""
        vector_store.initialize(sample_documents)
        assert vector_store._vectorstore is not None
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_similarity_search(self, vector_store, sample_documents):
        """Test similarity search."""
        vector_store.initialize(sample_documents)
        
        results = vector_store.similarity_search("task decomposition", k=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2


class TestDocumentStore:
    """Test DocumentStore class."""
    
    def test_add_and_get_documents(self, document_store, sample_documents):
        """Test adding and retrieving documents."""
        doc_ids = ["doc1", "doc2", "doc3"]
        
        document_store.add_documents(doc_ids, sample_documents)
        
        retrieved = document_store.get_document("doc1")
        assert retrieved is not None
        assert retrieved.page_content == sample_documents[0].page_content
    
    def test_get_multiple_documents(self, document_store, sample_documents):
        """Test retrieving multiple documents."""
        doc_ids = ["doc1", "doc2", "doc3"]
        
        document_store.add_documents(doc_ids, sample_documents)
        
        retrieved = document_store.get_documents(["doc1", "doc3"])
        assert len(retrieved) == 2
        assert retrieved[0].page_content == sample_documents[0].page_content

