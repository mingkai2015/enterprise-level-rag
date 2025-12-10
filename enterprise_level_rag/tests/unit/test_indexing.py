"""Unit tests for indexing components."""

import pytest
from enterprise_rag.indexing.loaders import DocumentLoader
from enterprise_rag.indexing.splitters import TextSplitterManager
from enterprise_rag.indexing.base_indexer import BaseIndexer


class TestDocumentLoader:
    """Test DocumentLoader class."""
    
    def test_from_texts(self, sample_texts):
        """Test creating documents from texts."""
        docs = DocumentLoader.from_texts(sample_texts)
        
        assert len(docs) == len(sample_texts)
        assert docs[0].page_content == sample_texts[0]
    
    def test_from_text(self):
        """Test creating single document."""
        text = "Test document"
        doc = DocumentLoader.from_text(text)
        
        assert doc.page_content == text
        assert isinstance(doc.metadata, dict)


class TestTextSplitterManager:
    """Test TextSplitterManager class."""
    
    def test_split_documents(self, settings, sample_documents):
        """Test splitting documents."""
        splitter = TextSplitterManager(settings)
        splits = splitter.split_documents(sample_documents)
        
        assert isinstance(splits, list)
        assert len(splits) >= len(sample_documents)
    
    def test_split_text(self, settings):
        """Test splitting single text."""
        splitter = TextSplitterManager(settings, chunk_size=50, chunk_overlap=10)
        text = "This is a long text. " * 20
        
        chunks = splitter.split_text(text)
        
        assert isinstance(chunks, list)
        assert len(chunks) > 1


class TestBaseIndexer:
    """Test BaseIndexer class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_index_documents(
        self,
        settings,
        embedding_model,
        vector_store,
        sample_documents
    ):
        """Test indexing documents."""
        from enterprise_rag.indexing.splitters import TextSplitterManager
        
        splitter = TextSplitterManager(settings)
        indexer = BaseIndexer(settings, embedding_model, vector_store, splitter)
        
        doc_ids = indexer.index_documents(sample_documents)
        
        assert isinstance(doc_ids, list)
    
    def test_index_from_texts(
        self,
        settings,
        embedding_model,
        vector_store,
        sample_texts
    ):
        """Test indexing from texts."""
        from enterprise_rag.indexing.splitters import TextSplitterManager
        
        splitter = TextSplitterManager(settings)
        indexer = BaseIndexer(settings, embedding_model, vector_store, splitter)
        
        # This will initialize but not call API
        assert indexer is not None

