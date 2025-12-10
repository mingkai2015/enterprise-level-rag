"""Unit tests for query transformation components."""

import pytest
from enterprise_rag.query_transform.multi_query import MultiQueryTransformer
from enterprise_rag.query_transform.rag_fusion import RAGFusionTransformer
from enterprise_rag.query_transform.decomposition import DecompositionTransformer
from enterprise_rag.query_transform.step_back import StepBackTransformer
from enterprise_rag.query_transform.hyde import HyDETransformer


class TestMultiQueryTransformer:
    """Test MultiQueryTransformer class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_transform(self, llm):
        """Test multi-query generation."""
        transformer = MultiQueryTransformer(llm, count=3)
        
        queries = transformer.transform("What is task decomposition?")
        
        assert isinstance(queries, list)
        assert len(queries) > 0


class TestRAGFusionTransformer:
    """Test RAGFusionTransformer class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_transform(self, llm):
        """Test RAG-Fusion query generation."""
        transformer = RAGFusionTransformer(llm, count=3)
        
        queries = transformer.transform("What is RAG?")
        
        assert isinstance(queries, list)
        assert len(queries) > 0


class TestDecompositionTransformer:
    """Test DecompositionTransformer class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_decompose(self, llm):
        """Test query decomposition."""
        transformer = DecompositionTransformer(llm, count=3)
        
        sub_questions = transformer.decompose(
            "What are the main components of an LLM agent?"
        )
        
        assert isinstance(sub_questions, list)
        assert len(sub_questions) > 0
    
    def test_format_qa_pair(self, llm):
        """Test Q&A pair formatting."""
        transformer = DecompositionTransformer(llm)
        
        formatted = transformer.format_qa_pair("Question?", "Answer.")
        
        assert "Question:" in formatted
        assert "Answer:" in formatted


class TestStepBackTransformer:
    """Test StepBackTransformer class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_generate_step_back_question(self, llm):
        """Test step-back question generation."""
        transformer = StepBackTransformer(llm)
        
        step_back_q = transformer.generate_step_back_question(
            "What is task decomposition for LLM agents?"
        )
        
        assert isinstance(step_back_q, str)
        assert len(step_back_q) > 0


class TestHyDETransformer:
    """Test HyDETransformer class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_generate_hypothetical_document(self, llm):
        """Test hypothetical document generation."""
        transformer = HyDETransformer(llm)
        
        hyp_doc = transformer.generate_hypothetical_document(
            "What is retrieval-augmented generation?"
        )
        
        assert isinstance(hyp_doc, str)
        assert len(hyp_doc) > 0

