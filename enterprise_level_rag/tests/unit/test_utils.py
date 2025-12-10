"""Unit tests for utility functions."""

import pytest
from enterprise_rag.utils.token_counter import num_tokens_from_string, count_tokens
from enterprise_rag.utils.logger import get_logger
from enterprise_rag.utils.serialization import serialize_docs, deserialize_docs
from enterprise_rag.utils.helpers import format_docs, cosine_similarity
from langchain_core.documents import Document


class TestTokenCounter:
    """Test token counting utilities."""
    
    def test_num_tokens_from_string(self):
        """Test token counting for string."""
        text = "This is a test string."
        tokens = num_tokens_from_string(text)
        
        assert isinstance(tokens, int)
        assert tokens > 0
    
    def test_count_tokens(self):
        """Test token counting for documents."""
        docs = [
            Document(page_content="First document"),
            Document(page_content="Second document"),
        ]
        
        total_tokens = count_tokens(docs)
        
        assert isinstance(total_tokens, int)
        assert total_tokens > 0


class TestLogger:
    """Test logging utilities."""
    
    def test_get_logger(self):
        """Test logger creation."""
        logger = get_logger("test_logger")
        
        assert logger is not None
        assert logger.name == "test_logger"
    
    def test_get_logger_with_level(self):
        """Test logger creation with custom level."""
        logger = get_logger("test_logger", level="DEBUG")
        
        assert logger.level == 10  # DEBUG level


class TestSerialization:
    """Test serialization utilities."""
    
    def test_serialize_deserialize_docs(self):
        """Test document serialization and deserialization."""
        original_docs = [
            Document(page_content="Content 1", metadata={"key": "value1"}),
            Document(page_content="Content 2", metadata={"key": "value2"}),
        ]
        
        # Serialize
        serialized = serialize_docs(original_docs)
        assert isinstance(serialized, list)
        assert len(serialized) == len(original_docs)
        
        # Deserialize
        deserialized = deserialize_docs(serialized)
        assert isinstance(deserialized, list)
        assert len(deserialized) == len(original_docs)
        assert deserialized[0].page_content == original_docs[0].page_content


class TestHelpers:
    """Test helper utilities."""
    
    def test_format_docs(self):
        """Test document formatting."""
        docs = [
            Document(page_content="Doc 1"),
            Document(page_content="Doc 2"),
        ]
        
        formatted = format_docs(docs)
        
        assert isinstance(formatted, str)
        assert "Doc 1" in formatted
        assert "Doc 2" in formatted
        assert "\n\n" in formatted
    
    def test_cosine_similarity(self):
        """Test cosine similarity calculation."""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        
        sim = cosine_similarity(vec1, vec2)
        
        assert isinstance(sim, float)
        assert 0.99 <= sim <= 1.01  # Should be ~1.0
    
    def test_cosine_similarity_orthogonal(self):
        """Test cosine similarity for orthogonal vectors."""
        vec1 = [1.0, 0.0]
        vec2 = [0.0, 1.0]
        
        sim = cosine_similarity(vec1, vec2)
        
        assert abs(sim) < 0.01  # Should be ~0.0

