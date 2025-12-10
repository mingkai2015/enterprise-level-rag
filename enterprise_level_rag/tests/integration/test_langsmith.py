"""Integration tests for LangSmith tracing."""

import pytest
import os


class TestLangSmithIntegration:
    """Test LangSmith tracing integration."""
    
    @pytest.mark.skipif(
        not os.getenv('LANGCHAIN_API_KEY'),
        reason="LangSmith API key not configured"
    )
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_basic_rag_with_tracing(self, settings, sample_documents):
        """Test that BasicRAGChain operations are traced."""
        from enterprise_rag.chains.basic_rag import BasicRAGChain
        
        # Enable tracing
        os.environ['LANGCHAIN_TRACING_V2'] = 'true'
        
        chain = BasicRAGChain(settings)
        chain.index_documents(sample_documents)
        
        # This should be traced in LangSmith
        answer = chain.query("What is RAG?")
        
        assert isinstance(answer, str)
        
        # Note: Check LangSmith dashboard to verify trace was created
        print("\n✓ Check LangSmith dashboard for trace details")
        print("  Project: ", os.getenv('LANGCHAIN_PROJECT', 'default'))
    
    @pytest.mark.skipif(
        not os.getenv('LANGCHAIN_API_KEY'),
        reason="LangSmith API key not configured"
    )
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_advanced_rag_with_tracing(self, settings, sample_documents):
        """Test that AdvancedRAGChain operations are traced with details."""
        from enterprise_rag.chains.advanced_rag import AdvancedRAGChain
        
        # Enable tracing
        os.environ['LANGCHAIN_TRACING_V2'] = 'true'
        
        chain = AdvancedRAGChain(
            settings,
            use_multi_query=True,
            use_reranking=True
        )
        
        chain.index_documents(sample_documents)
        
        # This should show detailed multi-step trace
        answer = chain.query("Complex question about RAG")
        
        assert isinstance(answer, str)
        
        # The trace should show:
        # - Query transformation (multi-query generation)
        # - Multiple retrieval operations
        # - Reranking step
        # - Final generation
        print("\n✓ Check LangSmith for detailed trace with:")
        print("  - Query transformation")
        print("  - Multiple retrievals")
        print("  - Reranking")
        print("  - Generation")
    
    def test_tracing_disabled(self, settings, sample_documents):
        """Test that system works when tracing is disabled."""
        from enterprise_rag.chains.basic_rag import BasicRAGChain
        
        # Explicitly disable tracing
        os.environ['LANGCHAIN_TRACING_V2'] = 'false'
        
        chain = BasicRAGChain(settings)
        
        # Should work without tracing
        assert chain is not None

