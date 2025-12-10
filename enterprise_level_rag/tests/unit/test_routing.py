"""Unit tests for routing components."""

import pytest
from enterprise_rag.routing.logical_router import LogicalRouter
from enterprise_rag.routing.semantic_router import SemanticRouter
from enterprise_rag.routing.query_structurer import QueryStructurer


class TestLogicalRouter:
    """Test LogicalRouter class."""
    
    def test_register_route(self, llm):
        """Test route registration."""
        router = LogicalRouter(llm)
        
        def handler(question):
            return "Handled"
        
        router.register_route("general", handler)
        
        assert "general" in router.routes
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_route(self, llm):
        """Test question routing."""
        router = LogicalRouter(llm)
        
        datasource = router.route("How do I use Python for data analysis?")
        
        assert datasource in ["general", "technical", "business"]


class TestSemanticRouter:
    """Test SemanticRouter class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_add_route(self, embedding_model):
        """Test adding routes."""
        router = SemanticRouter(embedding_model)
        
        def physics_handler(q):
            return "Physics answer"
        
        def math_handler(q):
            return "Math answer"
        
        router.add_route(
            "physics",
            "You are a physics professor answering physics questions",
            physics_handler
        )
        
        router.add_route(
            "math",
            "You are a mathematician answering math questions",
            math_handler
        )
        
        assert len(router.routes) == 2
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_route(self, embedding_model):
        """Test semantic routing."""
        router = SemanticRouter(embedding_model)
        
        def handler(q):
            return "Answer"
        
        router.add_route("physics", "physics concepts and theories", handler)
        router.add_route("math", "mathematical calculations and proofs", handler)
        
        route = router.route("What is a black hole?")
        
        assert route in ["physics", "math"]


class TestQueryStructurer:
    """Test QueryStructurer class."""
    
    @pytest.mark.skipif(
        pytest.config.getoption("--skip-api") if hasattr(pytest, 'config') else True,
        reason="Skipping API tests"
    )
    def test_structure(self, llm):
        """Test query structuring."""
        structurer = QueryStructurer(llm)
        
        structured = structurer.structure(
            "Find technical articles about Python"
        )
        
        assert structured.content_search is not None
        assert isinstance(structured.content_search, str)

