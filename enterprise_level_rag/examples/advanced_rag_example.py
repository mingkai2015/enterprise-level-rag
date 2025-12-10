"""
Advanced RAG Example

This example demonstrates multiple advanced techniques together:
- HyDE (Hypothetical Document Embeddings)
- Step-Back prompting
- Query decomposition
- All combined for optimal retrieval
"""

from enterprise_rag.chains.advanced_rag import AdvancedRAGChain
from enterprise_rag.config.settings import Settings


def main():
    """Run advanced RAG example."""
    settings = Settings()
    
    print("=" * 60)
    print("Advanced RAG Example")
    print("=" * 60)
    
    # Sample documents
    documents_text = [
        """
        Chain-of-thought prompting encourages LLMs to show their reasoning 
        step-by-step, which improves performance on complex reasoning tasks.
        """,
        """
        Few-shot learning provides the model with examples before asking it 
        to perform a task, helping it understand the desired format and approach.
        """,
        """
        Retrieval-augmented generation grounds LLM responses in factual 
        documents, reducing hallucinations and improving accuracy.
        """,
        """
        Fine-tuning adapts a pre-trained model to specific tasks or domains 
        by training on task-specific data.
        """,
    ]
    
    # Example 1: HyDE
    print("\n1. HyDE (Hypothetical Document Embeddings)")
    print("-" * 60)
    
    chain_hyde = AdvancedRAGChain(settings, use_hyde=True)
    chain_hyde.index_from_texts(documents_text)
    
    question = "What are prompting techniques for LLMs?"
    print(f"\n   Question: {question}")
    print("\n   HyDE process:")
    print("   - Generate a hypothetical answer")
    print("   - Use the answer for retrieval")
    print("   - Retrieve similar documents")
    print("   - Generate final answer")
    
    answer = chain_hyde.query(question, k=2)
    print(f"\n   Answer: {answer[:200]}...")
    
    # Example 2: Step-Back Prompting
    print("\n\n2. Step-Back Prompting")
    print("-" * 60)
    
    chain_stepback = AdvancedRAGChain(settings, use_step_back=True)
    chain_stepback.index_from_texts(documents_text)
    
    question = "How does chain-of-thought prompting improve reasoning?"
    print(f"\n   Question: {question}")
    print("\n   Step-Back process:")
    print("   - Generate a more generic question")
    print("   - Retrieve for both questions")
    print("   - Combine contexts for better answer")
    
    answer = chain_stepback.query(question, k=2)
    print(f"\n   Answer: {answer[:200]}...")
    
    # Example 3: Combining techniques
    print("\n\n3. Combined Advanced Techniques")
    print("-" * 60)
    
    chain_combined = AdvancedRAGChain(
        settings,
        use_rag_fusion=True,
        use_reranking=True
    )
    chain_combined.index_from_texts(documents_text)
    
    question = "What is the best way to improve LLM performance?"
    print(f"\n   Question: {question}")
    print("\n   Using: RAG-Fusion + Reranking")
    
    answer, sources = chain_combined.query_with_sources(question, k=3)
    print(f"\n   Answer: {answer[:200]}...")
    print(f"   Sources used: {len(sources)}")
    
    print("\n" + "=" * 60)
    print("Advanced RAG example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

