"""
Routing Example

This example demonstrates query routing:
- Logical routing using function calling
- Semantic routing using embeddings
- Directing queries to appropriate handlers
"""

from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.routing.logical_router import LogicalRouter
from enterprise_rag.routing.semantic_router import SemanticRouter


def general_handler(question: str, **kwargs) -> str:
    """Handle general knowledge questions."""
    return f"[GENERAL] Handling: {question}"


def technical_handler(question: str, **kwargs) -> str:
    """Handle technical questions."""
    return f"[TECHNICAL] Handling: {question}"


def business_handler(question: str, **kwargs) -> str:
    """Handle business questions."""
    return f"[BUSINESS] Handling: {question}"


def main():
    """Run routing examples."""
    settings = Settings()
    
    print("=" * 60)
    print("Routing Example")
    print("=" * 60)
    
    # Example 1: Logical Routing
    print("\n1. Logical Routing (using function calling)")
    print("-" * 60)
    
    llm = LanguageModel(settings)
    logical_router = LogicalRouter(llm)
    
    # Register routes
    logical_router.register_route("general", general_handler)
    logical_router.register_route("technical", technical_handler)
    logical_router.register_route("business", business_handler)
    
    test_questions = [
        "What is the capital of France?",
        "How do I implement a binary search in Python?",
        "What is the best pricing strategy for SaaS products?",
    ]
    
    for question in test_questions:
        route = logical_router.route(question)
        print(f"\n   Q: {question}")
        print(f"   Routed to: {route}")
    
    # Example 2: Semantic Routing
    print("\n\n2. Semantic Routing (using embeddings)")
    print("-" * 60)
    
    embedding_model = EmbeddingModel(settings)
    semantic_router = SemanticRouter(embedding_model)
    
    # Add routes with template descriptions
    semantic_router.add_route(
        "physics",
        "You are a physics professor answering questions about physics, "
        "mechanics, thermodynamics, and physical phenomena.",
        lambda q, **kw: f"[PHYSICS] {q}"
    )
    
    semantic_router.add_route(
        "math",
        "You are a mathematician answering questions about mathematics, "
        "algebra, calculus, and mathematical proofs.",
        lambda q, **kw: f"[MATH] {q}"
    )
    
    test_questions = [
        "What is Newton's second law?",
        "How do you prove the Pythagorean theorem?",
        "Explain quantum entanglement",
    ]
    
    for question in test_questions:
        route = semantic_router.route(question)
        print(f"\n   Q: {question}")
        print(f"   Routed to: {route}")
    
    print("\n" + "=" * 60)
    print("Routing example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

