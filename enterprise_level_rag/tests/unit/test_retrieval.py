"""Unit tests for retrieval components."""

import pytest
from enterprise_rag.retrieval.base_retriever import BaseRetriever
from enterprise_rag.retrieval.reranker import Reranker
from langchain_core.documents import Document


class TestBaseRetriever:
    """Test BaseRetriever class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_retrieve(self, settings, vector_store, sample_documents):
        """Test document retrieval."""
        vector_store.initialize(sample_documents)
        retriever = BaseRetriever(settings, vector_store)
        
        results = retriever.retrieve("task decomposition", k=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2


class TestReranker:
    """Test Reranker class."""
    
    def test_reciprocal_rank_fusion(self):
        """Test RRF algorithm."""
        reranker = Reranker(k=60)
        
        doc1 = Document(page_content="Document 1")
        doc2 = Document(page_content="Document 2")
        doc3 = Document(page_content="Document 3")
        
        results = [
            [doc1, doc2, doc3],
            [doc2, doc1, doc3],
            [doc1, doc3, doc2],
        ]
        
        reranked = reranker.reciprocal_rank_fusion(results)
        
        assert isinstance(reranked, list)
        assert len(reranked) == 3
        # doc1 should have highest score (appears first in 2 lists)
        assert reranked[0][0].page_content == "Document 1"
    
    def test_get_unique_documents(self):
        """Test getting unique documents."""
        reranker = Reranker()
        
        doc1 = Document(page_content="Document 1")
        doc2 = Document(page_content="Document 2")
        
        results = [
            [doc1, doc2],
            [doc2, doc1],
        ]
        
        unique = reranker.get_unique_documents(results)
        
        assert len(unique) == 2

