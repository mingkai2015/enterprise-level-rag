"""
RAG-Fusion Example

This example demonstrates RAG-Fusion technique:
- Generates multiple related queries
- Uses Reciprocal Rank Fusion (RRF) for reranking
- Produces more comprehensive answers
"""

from enterprise_rag.chains.advanced_rag import AdvancedRAGChain
from enterprise_rag.config.settings import Settings


def main():
    """Run RAG-Fusion example."""
    settings = Settings()
    
    print("=" * 60)
    print("RAG-Fusion Example")
    print("=" * 60)
    
    # Create advanced chain with RAG-Fusion
    print("\n1. Initializing AdvancedRAGChain with RAG-Fusion...")
    chain = AdvancedRAGChain(
        settings,
        use_rag_fusion=True,
        use_reranking=True
    )
    
    # Sample documents about RAG techniques
    documents_text = [
        "RAG combines retrieval with generation for grounded responses.",
        "Query transformation improves retrieval by reformulating questions.",
        "Document reranking uses reciprocal rank fusion to combine results.",
        "Embedding models convert text into vector representations.",
        "Similarity search finds the most relevant documents in vector space.",
        "Context length affects how much information can be used for generation.",
    ]
    
    print("\n2. Indexing documents...")
    chain.index_from_texts(documents_text)
    
    # Query with RAG-Fusion
    print("\n3. Querying with RAG-Fusion...")
    question = "How can I improve RAG retrieval quality?"
    
    print(f"\n   Original question: {question}")
    print("\n   RAG-Fusion process:")
    print("   - Generates related search queries")
    print("   - Retrieves documents for each query")
    print("   - Applies Reciprocal Rank Fusion")
    print("   - Generates answer from fused results")
    
    answer, sources = chain.query_with_sources(question, k=3)
    
    print(f"\n   Answer: {answer}")
    print(f"\n   Used {len(sources)} source documents")
    
    print("\n" + "=" * 60)
    print("RAG-Fusion example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

