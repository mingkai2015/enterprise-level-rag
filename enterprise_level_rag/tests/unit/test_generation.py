"""Unit tests for generation components."""

import pytest
from enterprise_rag.generation.base_generator import BaseGenerator
from enterprise_rag.generation.prompts import PromptManager
from langchain_core.documents import Document


class TestPromptManager:
    """Test PromptManager class."""
    
    def test_get_basic_rag_prompt(self):
        """Test basic RAG prompt retrieval."""
        prompt = PromptManager.get_basic_rag_prompt()
        assert prompt is not None
    
    def test_get_multi_query_prompt(self):
        """Test multi-query prompt retrieval."""
        prompt = PromptManager.get_multi_query_prompt(count=5)
        assert prompt is not None
    
    def test_get_hyde_prompt(self):
        """Test HyDE prompt retrieval."""
        prompt = PromptManager.get_hyde_prompt()
        assert prompt is not None


class TestBaseGenerator:
    """Test BaseGenerator class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_generate(self, llm):
        """Test answer generation."""
        generator = BaseGenerator(llm)
        
        documents = [
            Document(page_content="RAG combines retrieval with generation."),
            Document(page_content="Vector databases store embeddings."),
        ]
        
        answer = generator.generate(
            "What is RAG?",
            documents
        )
        
        assert isinstance(answer, str)
        assert len(answer) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_generate_with_context(self, llm):
        """Test generation with pre-formatted context."""
        generator = BaseGenerator(llm)
        
        context = "RAG is a technique that combines retrieval with generation."
        
        answer = generator.generate_with_context(
            "What is RAG?",
            context
        )
        
        assert isinstance(answer, str)
        assert len(answer) > 0

