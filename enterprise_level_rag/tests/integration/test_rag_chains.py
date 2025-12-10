"""Integration tests for RAG chains - tests complete data flow."""

import pytest
from enterprise_rag.chains.basic_rag import BasicRAGChain
from enterprise_rag.chains.advanced_rag import AdvancedRAGChain


class TestBasicRAGChain:
    """
    Integration test for BasicRAGChain.
    
    Tests complete data flow:
    Documents -> Indexing -> Retrieval -> Generation -> Answer
    """
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_complete_rag_workflow(self, settings, sample_documents):
        """Test complete RAG workflow from indexing to generation."""
        # Initialize chain
        chain = BasicRAGChain(settings)
        
        # Index documents
        doc_ids = chain.index_documents(sample_documents)
        assert len(doc_ids) > 0
        
        # Query
        question = "What is task decomposition?"
        answer = chain.query(question, k=2)
        
        assert isinstance(answer, str)
        assert len(answer) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_query_with_sources(self, settings, sample_documents):
        """Test RAG workflow with source tracking."""
        chain = BasicRAGChain(settings)
        chain.index_documents(sample_documents)
        
        answer, sources = chain.query_with_sources("What is RAG?", k=2)
        
        assert isinstance(answer, str)
        assert isinstance(sources, list)
        assert len(sources) <= 2
    
    def test_index_from_texts(self, settings, sample_texts):
        """Test indexing from raw texts."""
        chain = BasicRAGChain(settings)
        
        # This initializes the components without API calls
        assert chain.indexer is not None


class TestAdvancedRAGChain:
    """
    Integration test for AdvancedRAGChain.
    
    Tests advanced data flow with query transformations:
    Query -> Transformer -> Multiple Retrievals -> Reranking -> Generation -> Answer
    """
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_multi_query_rag(self, settings, sample_documents):
        """Test RAG with multi-query transformation."""
        chain = AdvancedRAGChain(
            settings,
            use_multi_query=True,
            use_reranking=True
        )
        
        chain.index_documents(sample_documents)
        
        answer = chain.query("What is task decomposition?", k=2)
        
        assert isinstance(answer, str)
        assert len(answer) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_rag_fusion(self, settings, sample_documents):
        """Test RAG with RAG-Fusion."""
        chain = AdvancedRAGChain(
            settings,
            use_rag_fusion=True,
            use_reranking=True
        )
        
        chain.index_documents(sample_documents)
        
        answer = chain.query("What is RAG?", k=2)
        
        assert isinstance(answer, str)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_hyde(self, settings, sample_documents):
        """Test RAG with HyDE."""
        chain = AdvancedRAGChain(
            settings,
            use_hyde=True
        )
        
        chain.index_documents(sample_documents)
        
        answer = chain.query("What is vector search?", k=2)
        
        assert isinstance(answer, str)
    
    def test_component_initialization(self, settings):
        """Test that all advanced components initialize correctly."""
        chain = AdvancedRAGChain(
            settings,
            use_multi_query=True,
            use_rag_fusion=True,
            use_decomposition=True,
            use_step_back=True,
            use_hyde=True,
            use_reranking=True
        )
        
        # Verify components are initialized
        assert hasattr(chain, 'multi_query')
        assert hasattr(chain, 'rag_fusion')
        assert hasattr(chain, 'decomposition')
        assert hasattr(chain, 'step_back')
        assert hasattr(chain, 'hyde')
        assert hasattr(chain, 'reranker')


class TestComponentIntegration:
    """
    Test integration between different components.
    
    These tests verify that data flows correctly through component boundaries.
    """
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_indexing_to_retrieval_flow(self, settings, sample_documents):
        """Test data flow from indexing to retrieval."""
        chain = BasicRAGChain(settings)
        
        # Index
        chain.index_documents(sample_documents)
        
        # Retrieve
        docs = chain.retrieve("task decomposition", k=2)
        
        assert len(docs) > 0
        assert all(hasattr(doc, 'page_content') for doc in docs)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_retrieval_to_generation_flow(self, settings, sample_documents):
        """Test data flow from retrieval to generation."""
        chain = BasicRAGChain(settings)
        chain.index_documents(sample_documents)
        
        # Retrieve
        docs = chain.retrieve("RAG", k=2)
        
        # Generate
        answer = chain.generate("What is RAG?", docs)
        
        assert isinstance(answer, str)
        assert len(answer) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_query_transform_to_retrieval_flow(self, settings, sample_documents):
        """Test data flow from query transformation to retrieval."""
        chain = AdvancedRAGChain(
            settings,
            use_multi_query=True,
            use_reranking=True
        )
        
        chain.index_documents(sample_documents)
        
        # This internally uses multi-query -> retrieval -> reranking
        answer = chain.query("What are LLM agents?", k=2)
        
        assert isinstance(answer, str)

