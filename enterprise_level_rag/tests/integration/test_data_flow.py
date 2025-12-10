"""Integration tests verifying complete data flow through all components."""

import pytest
from enterprise_rag.chains.basic_rag import BasicRAGChain
from enterprise_rag.chains.advanced_rag import AdvancedRAGChain


class TestCompleteDataFlow:
    """
    Test complete data flow through entire system.
    
    This validates that data flows correctly through all layers:
    Documents → Indexing → Retrieval → Generation → Answer
    """
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_end_to_end_basic_rag(self, settings, sample_documents):
        """
        Test complete data flow in BasicRAGChain.
        
        Flow tested:
        1. Document loading
        2. Text splitting
        3. Embedding generation
        4. Vector storage
        5. Query embedding
        6. Similarity search
        7. Document retrieval
        8. Context formatting
        9. Prompt construction
        10. LLM generation
        """
        # Initialize
        chain = BasicRAGChain(settings)
        
        # Step 1-4: Index documents
        doc_ids = chain.index_documents(sample_documents)
        assert len(doc_ids) > 0, "Indexing failed"
        
        # Step 5-7: Retrieve
        question = "What is task decomposition?"
        retrieved_docs = chain.retrieve(question, k=2)
        assert len(retrieved_docs) > 0, "Retrieval failed"
        assert len(retrieved_docs) <= 2, "Retrieved more than k documents"
        
        # Step 8-10: Generate
        answer = chain.generate(question, retrieved_docs)
        assert isinstance(answer, str), "Generation failed"
        assert len(answer) > 0, "Empty answer generated"
        
        # Complete flow
        full_answer = chain.query(question)
        assert isinstance(full_answer, str)
        assert len(full_answer) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_multi_query_data_flow(self, settings, sample_documents):
        """
        Test data flow with multi-query transformation.
        
        Flow tested:
        1. Original query
        2. Multi-query transformation (1 → 5 queries)
        3. Parallel retrieval (5 retrievals)
        4. Result combination
        5. Unique document extraction
        6. Final generation
        """
        chain = AdvancedRAGChain(
            settings,
            use_multi_query=True,
            use_reranking=False  # Test without reranking first
        )
        
        chain.index_documents(sample_documents)
        
        # This internally transforms query and retrieves
        answer = chain.query("What is RAG?", k=2)
        
        assert isinstance(answer, str)
        assert len(answer) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_rag_fusion_reranking_flow(self, settings, sample_documents):
        """
        Test data flow with RAG-Fusion and reranking.
        
        Flow tested:
        1. Original query
        2. RAG-Fusion transformation (1 → 4 related queries)
        3. Parallel retrieval (4 retrievals)
        4. Reciprocal Rank Fusion (RRF reranking)
        5. Top-K selection
        6. Final generation
        """
        chain = AdvancedRAGChain(
            settings,
            use_rag_fusion=True,
            use_reranking=True
        )
        
        chain.index_documents(sample_documents)
        
        # This tests the complete fusion → rerank → generate flow
        answer, sources = chain.query_with_sources("How does RAG work?", k=2)
        
        assert isinstance(answer, str)
        assert isinstance(sources, list)
        assert len(sources) <= 2
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_hyde_retrieval_flow(self, settings, sample_documents):
        """
        Test data flow with HyDE.
        
        Flow tested:
        1. Original query
        2. HyDE: Generate hypothetical document
        3. Embed hypothetical document
        4. Retrieve similar docs
        5. Generate final answer
        """
        chain = AdvancedRAGChain(
            settings,
            use_hyde=True
        )
        
        chain.index_documents(sample_documents)
        
        # This tests query → hypothetical doc → retrieval flow
        answer = chain.query("What is vector search?", k=2)
        
        assert isinstance(answer, str)
        assert len(answer) > 0
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_step_back_context_flow(self, settings, sample_documents):
        """
        Test data flow with step-back prompting.
        
        Flow tested:
        1. Original specific query
        2. Generate generic step-back query
        3. Retrieve for original query
        4. Retrieve for step-back query
        5. Combine both contexts
        6. Generate comprehensive answer
        """
        chain = AdvancedRAGChain(
            settings,
            use_step_back=True
        )
        
        chain.index_documents(sample_documents)
        
        # This tests dual retrieval and context combination
        answer = chain.query("How does task decomposition work for LLM agents?", k=2)
        
        assert isinstance(answer, str)
        assert len(answer) > 0


class TestComponentInteractionFlow:
    """
    Test interactions between different components.
    Validates that data transforms correctly at component boundaries.
    """
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_loader_to_splitter_flow(self, settings):
        """Test data flow from loader to splitter."""
        from enterprise_rag.indexing.loaders import DocumentLoader
        from enterprise_rag.indexing.splitters import TextSplitterManager
        
        # Load
        texts = ["This is a long document. " * 100]  # Long enough to split
        docs = DocumentLoader.from_texts(texts)
        
        assert len(docs) == 1
        
        # Split
        splitter = TextSplitterManager(settings, chunk_size=100, chunk_overlap=20)
        splits = splitter.split_documents(docs)
        
        # Verify data transformation
        assert len(splits) > 1, "Document should be split"
        assert all(hasattr(s, 'page_content') for s in splits)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_splitter_to_embeddings_flow(self, settings, embedding_model):
        """Test data flow from splitter to embeddings."""
        from enterprise_rag.indexing.loaders import DocumentLoader
        from enterprise_rag.indexing.splitters import TextSplitterManager
        
        # Prepare documents
        texts = ["Test document for embedding"]
        docs = DocumentLoader.from_texts(texts)
        
        splitter = TextSplitterManager(settings)
        splits = splitter.split_documents(docs)
        
        # Embed
        texts_to_embed = [doc.page_content for doc in splits]
        embeddings = embedding_model.embed_documents(texts_to_embed)
        
        # Verify transformation
        assert len(embeddings) == len(splits)
        assert all(isinstance(emb, list) for emb in embeddings)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_retrieval_to_generation_flow(self, settings, sample_documents):
        """Test data flow from retrieval to generation."""
        from enterprise_rag.chains.basic_rag import BasicRAGChain
        
        chain = BasicRAGChain(settings)
        chain.index_documents(sample_documents)
        
        # Retrieve
        docs = chain.retrieve("test query", k=2)
        
        # Generate
        answer = chain.generate("test question", docs)
        
        # Verify data transformation
        assert isinstance(docs, list)
        assert isinstance(answer, str)
        assert len(answer) > 0

