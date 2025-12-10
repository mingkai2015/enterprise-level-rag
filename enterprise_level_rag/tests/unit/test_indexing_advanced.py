"""Unit tests for advanced indexing components."""

import pytest
from enterprise_rag.indexing.multi_representation import MultiRepresentationIndexer
from enterprise_rag.indexing.raptor import RAPTORIndexer
from enterprise_rag.indexing.colbert import ColBERTRetriever
from langchain_core.documents import Document


class TestMultiRepresentationIndexer:
    """Test MultiRepresentationIndexer class (Part 12)."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_generate_summaries(
        self,
        settings,
        embedding_model,
        llm,
        vector_store,
        document_store
    ):
        """Test summary generation for documents."""
        indexer = MultiRepresentationIndexer(
            settings,
            embedding_model,
            llm,
            vector_store,
            document_store
        )
        
        documents = [
            Document(
                page_content="This is a long document about machine learning and AI.",
                metadata={"source": "test"}
            )
        ]
        
        summaries = indexer.generate_summaries(documents)
        
        assert isinstance(summaries, list)
        assert len(summaries) == len(documents)
        assert all(isinstance(s, str) for s in summaries)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_index_documents(
        self,
        settings,
        embedding_model,
        llm,
        vector_store,
        document_store
    ):
        """Test multi-representation indexing."""
        indexer = MultiRepresentationIndexer(
            settings,
            embedding_model,
            llm,
            vector_store,
            document_store
        )
        
        documents = [
            Document(page_content="Document about Python programming."),
            Document(page_content="Document about machine learning."),
        ]
        
        doc_ids = indexer.index_documents(documents)
        
        assert isinstance(doc_ids, list)
        assert len(doc_ids) == len(documents)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_retrieve_full_documents(
        self,
        settings,
        embedding_model,
        llm,
        vector_store,
        document_store,
        sample_documents
    ):
        """Test retrieval of full documents using summaries."""
        indexer = MultiRepresentationIndexer(
            settings,
            embedding_model,
            llm,
            vector_store,
            document_store
        )
        
        # Index documents
        doc_ids = indexer.index_documents(sample_documents)
        
        # Retrieve (searches summaries, returns full docs)
        full_docs = indexer.retrieve_full_documents("task decomposition", k=2)
        
        assert isinstance(full_docs, list)
        assert len(full_docs) <= 2
        assert all(isinstance(doc, Document) for doc in full_docs)


class TestRAPTORIndexer:
    """Test RAPTOR hierarchical indexing (Part 13)."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_build_tree(
        self,
        settings,
        embedding_model,
        llm,
        sample_documents
    ):
        """Test RAPTOR tree building."""
        indexer = RAPTORIndexer(
            settings,
            embedding_model,
            llm,
            max_clusters=2,
            max_levels=2
        )
        
        tree = indexer.build_tree(sample_documents)
        
        assert isinstance(tree, dict)
        assert 0 in tree  # Level 0 should exist
        assert len(tree[0]) == len(sample_documents)
    
    def test_cluster_documents(
        self,
        settings,
        embedding_model,
        llm
    ):
        """Test document clustering."""
        indexer = RAPTORIndexer(
            settings,
            embedding_model,
            llm
        )
        
        docs = [
            Document(page_content="Python programming"),
            Document(page_content="Machine learning"),
            Document(page_content="Data science"),
        ]
        
        clusters = indexer._cluster_documents(docs, n_clusters=2)
        
        assert isinstance(clusters, dict)
        assert len(clusters) <= 2
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_hierarchical_retrieval(
        self,
        settings,
        embedding_model,
        llm,
        sample_documents
    ):
        """Test hierarchical retrieval."""
        indexer = RAPTORIndexer(settings, embedding_model, llm)
        indexer.build_tree(sample_documents)
        
        # Get query embedding
        query_emb = embedding_model.embed_query("What is task decomposition?")
        
        # Retrieve
        results = indexer.retrieve_hierarchical(query_emb, k=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2


class TestColBERTRetriever:
    """Test ColBERT token-level retrieval (Part 14)."""
    
    def test_initialization(self, settings, embedding_model):
        """Test ColBERT initialization."""
        retriever = ColBERTRetriever(settings, embedding_model)
        
        assert retriever is not None
        assert len(retriever.documents) == 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_index_and_retrieve(
        self,
        settings,
        embedding_model,
        sample_documents
    ):
        """Test ColBERT indexing and retrieval."""
        retriever = ColBERTRetriever(settings, embedding_model)
        
        # Index
        retriever.index_documents(sample_documents)
        assert len(retriever.documents) == len(sample_documents)
        
        # Retrieve
        results = retriever.retrieve("task decomposition", k=2)
        
        assert isinstance(results, list)
        assert len(results) <= 2
        assert all(isinstance(doc, Document) for doc, score in results)
        assert all(isinstance(score, float) for doc, score in results)
    
    def test_tokenization(self, settings, embedding_model):
        """Test token-level operations."""
        retriever = ColBERTRetriever(settings, embedding_model)
        
        text = "This is a test sentence"
        tokens = retriever._tokenize(text)
        
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)

