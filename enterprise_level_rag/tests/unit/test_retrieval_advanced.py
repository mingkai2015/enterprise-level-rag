"""Unit tests for advanced retrieval components."""

import pytest
from enterprise_rag.retrieval.crag import CRAGRetriever, RelevanceDecision
from enterprise_rag.retrieval.self_rag import SelfRAGRetriever
from langchain_core.documents import Document


class TestCRAGRetriever:
    """Test CRAG corrective retrieval (Part 16)."""
    
    def test_initialization(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test CRAG initialization."""
        crag = CRAGRetriever(
            settings,
            llm,
            base_retriever,
            enable_web_search=False
        )
        
        assert crag is not None
        assert crag.enable_web_search == False
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_assess_relevance(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test relevance assessment."""
        crag = CRAGRetriever(settings, llm, base_retriever)
        
        docs = [
            Document(page_content="Python is a programming language"),
            Document(page_content="The weather is sunny today"),
        ]
        
        scores = crag._assess_relevance("What is Python?", docs)
        
        assert isinstance(scores, list)
        assert len(scores) == len(docs)
        assert all(isinstance(s, bool) for s in scores)
    
    def test_make_decision(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test relevance decision making."""
        crag = CRAGRetriever(settings, llm, base_retriever)
        
        # Test CORRECT case
        scores = [True, True, True]
        decision = crag._make_decision(scores)
        assert decision == RelevanceDecision.CORRECT
        
        # Test AMBIGUOUS case
        scores = [True, False, True]
        decision = crag._make_decision(scores)
        assert decision == RelevanceDecision.AMBIGUOUS
        
        # Test INCORRECT case
        scores = [False, False, False]
        decision = crag._make_decision(scores)
        assert decision == RelevanceDecision.INCORRECT
    
    def test_refine_knowledge(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test knowledge refinement."""
        crag = CRAGRetriever(settings, llm, base_retriever)
        
        docs = [
            Document(page_content="Relevant doc 1"),
            Document(page_content="Irrelevant doc"),
            Document(page_content="Relevant doc 2"),
        ]
        scores = [True, False, True]
        
        refined = crag._refine_knowledge(docs, scores)
        
        assert isinstance(refined, list)
        assert len(refined) == 2  # Only relevant docs
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_retrieve(
        self,
        settings,
        llm,
        base_retriever,
        sample_documents
    ):
        """Test CRAG retrieval."""
        # Setup base retriever
        base_retriever.indexer.index_documents(sample_documents)
        
        crag = CRAGRetriever(settings, llm, base_retriever)
        
        result = crag.retrieve("What is task decomposition?", k=3)
        
        assert isinstance(result, dict)
        assert "documents" in result
        assert "decision" in result
        assert "corrective_action" in result


class TestSelfRAGRetriever:
    """Test Self-RAG retrieval (Part 17)."""
    
    def test_initialization(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test Self-RAG initialization."""
        self_rag = SelfRAGRetriever(
            settings,
            llm,
            base_retriever,
            max_retries=2
        )
        
        assert self_rag is not None
        assert self_rag.max_retries == 2
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_decide_to_retrieve(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test retrieval decision."""
        self_rag = SelfRAGRetriever(settings, llm, base_retriever)
        
        # Question that needs retrieval
        needs_it = self_rag._decide_to_retrieve("What is the capital of France?")
        assert isinstance(needs_it, bool)
        
        # Simple conversational question
        no_need = self_rag._decide_to_retrieve("How are you?")
        assert isinstance(no_need, bool)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_grade_relevance(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test document relevance grading."""
        self_rag = SelfRAGRetriever(settings, llm, base_retriever)
        
        doc = Document(page_content="Python is a programming language")
        
        is_relevant = self_rag._grade_relevance("What is Python?", doc)
        assert isinstance(is_relevant, bool)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_check_hallucination(
        self,
        settings,
        llm,
        base_retriever
    ):
        """Test hallucination detection."""
        self_rag = SelfRAGRetriever(settings, llm, base_retriever)
        
        docs = [
            Document(page_content="Python is a programming language created by Guido van Rossum")
        ]
        
        # Grounded answer
        answer = "Python is a programming language"
        is_grounded = self_rag._check_hallucination(docs, answer)
        assert isinstance(is_grounded, bool)
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_query(
        self,
        settings,
        llm,
        base_retriever,
        sample_documents
    ):
        """Test Self-RAG query."""
        # Setup
        base_retriever.indexer.index_documents(sample_documents)
        
        self_rag = SelfRAGRetriever(settings, llm, base_retriever)
        
        result = self_rag.query("What is task decomposition?", k=3)
        
        assert isinstance(result, dict)
        assert "answer" in result
        assert "retrieved" in result
        assert "documents" in result
        assert "reflections" in result
        
        # Check answer
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

