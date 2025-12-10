"""Integration tests for advanced RAG features (Parts 13-17)."""

import pytest
from langchain_core.documents import Document


class TestRAPTORIntegration:
    """Integration test for RAPTOR (Part 13)."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_raptor_end_to_end(
        self,
        settings,
        embedding_model,
        llm
    ):
        """Test RAPTOR end-to-end workflow."""
        from enterprise_rag.indexing.raptor import RAPTORIndexer
        
        # Create sample documents
        docs = [
            Document(page_content="Python is a programming language created by Guido van Rossum."),
            Document(page_content="Python supports multiple programming paradigms."),
            Document(page_content="Machine learning is a type of artificial intelligence."),
            Document(page_content="Neural networks are used in deep learning."),
            Document(page_content="RAG combines retrieval and generation."),
        ]
        
        # Build RAPTOR tree
        indexer = RAPTORIndexer(
            settings,
            embedding_model,
            llm,
            max_clusters=2,
            max_levels=2
        )
        
        tree = indexer.build_tree(docs)
        
        # Verify tree structure
        assert isinstance(tree, dict)
        assert len(tree) >= 1  # At least base level
        
        # Test retrieval
        query_emb = embedding_model.embed_query("What is Python?")
        results = indexer.retrieve_hierarchical(query_emb, k=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2


class TestColBERTIntegration:
    """Integration test for ColBERT (Part 14)."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_colbert_end_to_end(
        self,
        settings,
        embedding_model
    ):
        """Test ColBERT end-to-end workflow."""
        from enterprise_rag.indexing.colbert import ColBERTRetriever
        
        # Create documents
        docs = [
            Document(page_content="Python programming language is widely used for data science."),
            Document(page_content="Machine learning models can be trained using Python libraries."),
            Document(page_content="Natural language processing is a subfield of AI."),
        ]
        
        # Index with ColBERT
        retriever = ColBERTRetriever(settings, embedding_model)
        retriever.index_documents(docs)
        
        # Retrieve with token-level matching
        results = retriever.retrieve("Python data science", k=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2
        assert all(isinstance(doc, Document) for doc, score in results)
        
        # Test explanation
        if results:
            explanation = retriever.explain_retrieval("Python", 0)
            assert isinstance(explanation, dict)
            assert "maxsim_score" in explanation


class TestCRAGIntegration:
    """Integration test for CRAG (Part 16)."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_crag_end_to_end(
        self,
        settings,
        llm,
        base_retriever,
        sample_documents
    ):
        """Test CRAG end-to-end workflow."""
        from enterprise_rag.retrieval.crag import CRAGRetriever
        
        # Index documents
        base_retriever.indexer.index_documents(sample_documents)
        
        # Create CRAG retriever
        crag = CRAGRetriever(
            settings,
            llm,
            base_retriever,
            enable_web_search=False
        )
        
        # Test with relevant query
        result = crag.retrieve("What is task decomposition?", k=3)
        
        assert isinstance(result, dict)
        assert "documents" in result
        assert "decision" in result
        assert "corrective_action" in result
        
        # Documents should be returned
        assert len(result["documents"]) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_crag_with_irrelevant_query(
        self,
        settings,
        llm,
        base_retriever,
        sample_documents
    ):
        """Test CRAG with potentially irrelevant query."""
        from enterprise_rag.retrieval.crag import CRAGRetriever
        
        # Index documents about RAG
        base_retriever.indexer.index_documents(sample_documents)
        
        # Create CRAG
        crag = CRAGRetriever(settings, llm, base_retriever)
        
        # Query about unrelated topic
        result = crag.retrieve("What is the weather like?", k=3)
        
        assert isinstance(result, dict)
        # CRAG should detect low relevance and take corrective action
        assert result["decision"] in ["ambiguous", "incorrect", "correct"]


class TestSelfRAGIntegration:
    """Integration test for Self-RAG (Part 17)."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_self_rag_with_retrieval(
        self,
        settings,
        llm,
        base_retriever,
        sample_documents
    ):
        """Test Self-RAG with retrieval."""
        from enterprise_rag.retrieval.self_rag import SelfRAGRetriever
        
        # Index documents
        base_retriever.indexer.index_documents(sample_documents)
        
        # Create Self-RAG
        self_rag = SelfRAGRetriever(settings, llm, base_retriever)
        
        # Query that requires retrieval
        result = self_rag.query("What is task decomposition for LLM agents?", k=3)
        
        assert isinstance(result, dict)
        assert "answer" in result
        assert "retrieved" in result
        assert "documents" in result
        assert "reflections" in result
        
        # Should have retrieved
        assert result["retrieved"] == True
        
        # Should have reflections
        reflections = result["reflections"]
        assert "needs_retrieval" in reflections
        assert "is_grounded" in reflections
        assert "is_useful" in reflections
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_self_rag_without_retrieval(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test Self-RAG deciding not to retrieve."""
        from enterprise_rag.retrieval.self_rag import SelfRAGRetriever
        
        self_rag = SelfRAGRetriever(settings, llm, base_retriever)
        
        # Simple conversational query
        result = self_rag.query("Hello, how are you?")
        
        assert isinstance(result, dict)
        assert "answer" in result
        
        # May or may not retrieve depending on LLM decision
        # Just verify structure is correct
        if not result["retrieved"]:
            assert len(result["documents"]) == 0


class TestAdvancedFeaturesComparison:
    """Compare different advanced RAG techniques."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_compare_retrieval_methods(
        self,
        settings,
        embedding_model,
        llm,
        base_retriever,
        sample_documents
    ):
        """Compare basic, ColBERT, and CRAG retrieval."""
        from enterprise_rag.indexing.colbert import ColBERTRetriever
        from enterprise_rag.retrieval.crag import CRAGRetriever
        
        # Setup
        base_retriever.indexer.index_documents(sample_documents)
        
        query = "What is task decomposition?"
        
        # Basic retrieval
        basic_results = base_retriever.retrieve(query, k=2)
        
        # ColBERT retrieval
        colbert = ColBERTRetriever(settings, embedding_model)
        colbert.index_documents(sample_documents)
        colbert_results = colbert.retrieve(query, k=2)
        
        # CRAG retrieval
        crag = CRAGRetriever(settings, llm, base_retriever)
        crag_result = crag.retrieve(query, k=2)
        
        # All should return results
        assert len(basic_results) > 0
        assert len(colbert_results) > 0
        assert len(crag_result["documents"]) > 0
        
        # CRAG should have additional metadata
        assert "decision" in crag_result
        assert "corrective_action" in crag_result

