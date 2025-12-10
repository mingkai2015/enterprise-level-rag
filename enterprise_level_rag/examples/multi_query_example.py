"""
Multi-Query RAG Example

This example demonstrates query transformation using Multi-Query technique:
- Generates multiple perspectives of the same question
- Retrieves documents for each perspective
- Combines results for better coverage
"""

from enterprise_rag.chains.advanced_rag import AdvancedRAGChain
from enterprise_rag.config.settings import Settings


def main():
    """Run multi-query RAG example."""
    settings = Settings()
    
    print("=" * 60)
    print("Multi-Query RAG Example")
    print("=" * 60)
    
    # Create advanced chain with multi-query enabled
    print("\n1. Initializing AdvancedRAGChain with Multi-Query...")
    chain = AdvancedRAGChain(
        settings,
        use_multi_query=True,
        use_reranking=True
    )
    
    # Sample documents
    documents_text = [
        "LLM agents use planning modules to decompose tasks into steps.",
        "Memory systems in agents store interaction history and learned information.",
        "Tool use allows agents to interact with external APIs and databases.",
        "Reflection mechanisms enable agents to learn from mistakes.",
        "Multi-agent systems coordinate multiple agents for complex tasks.",
    ]
    
    print("\n2. Indexing documents...")
    chain.index_from_texts(documents_text)
    
    # Query with multi-query transformation
    print("\n3. Querying with Multi-Query transformation...")
    question = "How do LLM agents work?"
    
    print(f"\n   Original question: {question}")
    print("\n   Multi-Query will:")
    print("   - Generate multiple query perspectives")
    print("   - Retrieve documents for each perspective")
    print("   - Combine and rerank results")
    
    answer = chain.query(question, k=3)
    
    print(f"\n   Answer: {answer}")
    
    print("\n" + "=" * 60)
    print("Multi-Query example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

