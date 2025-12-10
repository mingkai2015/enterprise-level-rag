"""
Basic RAG Example

This example demonstrates the fundamental RAG workflow:
1. Index documents
2. Query the system
3. Get answers
"""

from enterprise_rag.chains.basic_rag import BasicRAGChain
from enterprise_rag.config.settings import Settings


def main():
    """Run basic RAG example."""
    # Initialize settings
    settings = Settings()
    
    print("=" * 60)
    print("Basic RAG Example")
    print("=" * 60)
    
    # Create RAG chain
    print("\n1. Initializing BasicRAGChain...")
    chain = BasicRAGChain(settings)
    
    # Sample documents
    documents_text = [
        """
        Task decomposition is a technique used in LLM agents to break down 
        complex tasks into smaller, manageable steps. This allows agents to 
        handle sophisticated problems by solving simpler sub-problems first.
        """,
        """
        Retrieval-Augmented Generation (RAG) is a technique that combines 
        information retrieval with text generation. It retrieves relevant 
        documents from a knowledge base and uses them to ground the LLM's 
        response, reducing hallucinations.
        """,
        """
        Vector databases store embeddings - numerical representations of text 
        that capture semantic meaning. They enable efficient similarity search, 
        which is crucial for retrieval in RAG systems.
        """,
    ]
    
    # Index documents
    print("\n2. Indexing documents...")
    doc_ids = chain.index_from_texts(documents_text)
    print(f"   Indexed {len(doc_ids)} document chunks")
    
    # Query the system
    print("\n3. Querying the system...")
    questions = [
        "What is task decomposition?",
        "How does RAG work?",
        "What are vector databases used for?",
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n   Question {i}: {question}")
        
        # Get answer with sources
        answer, sources = chain.query_with_sources(question, k=2)
        
        print(f"   Answer: {answer[:200]}...")
        print(f"   Sources: {len(sources)} documents retrieved")
    
    print("\n" + "=" * 60)
    print("Basic RAG example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

