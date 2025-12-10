"""
Example: Advanced Indexing Techniques (RAPTOR & ColBERT)

This example demonstrates:
1. RAPTOR hierarchical indexing (Part 13)
2. ColBERT token-level retrieval (Part 14)
"""

import os
from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.indexing.raptor import RAPTORIndexer
from enterprise_rag.indexing.colbert import ColBERTRetriever
from langchain_core.documents import Document


def main():
    # Configuration
    settings = Settings(
        model_provider="ollama",  # or "openai"
        ollama_model="qwen3-coder:30b",
        ollama_embedding_model="nomic-embed-text"
    )
    
    # Initialize components
    embedding_model = EmbeddingModel(settings)
    llm = LanguageModel(settings, temperature=0)
    
    # Sample documents
    documents = [
        Document(page_content="Python is a high-level programming language known for its simplicity."),
        Document(page_content="Python supports object-oriented and functional programming paradigms."),
        Document(page_content="Machine learning in Python is facilitated by libraries like scikit-learn."),
        Document(page_content="TensorFlow and PyTorch are popular deep learning frameworks."),
        Document(page_content="Natural language processing can be done using NLTK and spaCy."),
        Document(page_content="Data analysis in Python uses pandas and NumPy libraries."),
    ]
    
    print("=" * 80)
    print("Part 13: RAPTOR - Hierarchical Indexing")
    print("=" * 80)
    
    # Build RAPTOR tree
    raptor = RAPTORIndexer(
        settings,
        embedding_model,
        llm,
        max_clusters=2,
        max_levels=3
    )
    
    print("\nBuilding RAPTOR tree...")
    tree = raptor.build_tree(documents)
    
    print(f"\nTree structure:")
    for level, docs in tree.items():
        print(f"  Level {level}: {len(docs)} documents")
        if level > 0:
            print(f"    (summaries of clusters)")
    
    # Hierarchical retrieval
    print("\nHierarchical retrieval:")
    query = "How to do machine learning with Python?"
    query_emb = embedding_model.embed_query(query)
    
    results = raptor.retrieve_hierarchical(query_emb, k=2)
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} documents:")
    for i, doc in enumerate(results):
        level = doc.metadata.get("level", 0)
        doc_type = doc.metadata.get("type", "original")
        print(f"\n  {i+1}. Level {level} ({doc_type})")
        print(f"     {doc.page_content[:100]}...")
    
    print("\n" + "=" * 80)
    print("Part 14: ColBERT - Token-Level Retrieval")
    print("=" * 80)
    
    # ColBERT indexing
    colbert = ColBERTRetriever(settings, embedding_model)
    
    print("\nIndexing documents with ColBERT...")
    colbert.index_documents(documents)
    print(f"Indexed {len(documents)} documents with token-level embeddings")
    
    # Token-level retrieval
    print("\nToken-level retrieval with MaxSim:")
    query = "Python machine learning"
    
    results = colbert.retrieve(query, k=3)
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} documents:")
    
    for i, (doc, score) in enumerate(results):
        print(f"\n  {i+1}. MaxSim score: {score:.4f}")
        print(f"     {doc.page_content}")
    
    # Explain retrieval
    if results:
        print("\n\nToken-level matching explanation for top result:")
        explanation = colbert.explain_retrieval(query, 0)
        print(f"MaxSim Score: {explanation['maxsim_score']:.4f}")
        print(f"Query tokens: {explanation['num_query_tokens']}")
        print(f"Document tokens: {explanation['num_doc_tokens']}")
        print("\nTop token matches:")
        for match in explanation["token_matches"][:5]:
            print(f"  '{match['query_token']}' → '{match['matched_doc_token']}' "
                  f"(sim: {match['similarity']:.3f})")
    
    print("\n" + "=" * 80)
    print("Comparison: RAPTOR vs ColBERT")
    print("=" * 80)
    
    print("\nRAPTOR:")
    print("  ✓ Creates hierarchical structure")
    print("  ✓ Good for multi-level information")
    print("  ✓ Summarizes clusters")
    print("  ✓ Tree traversal retrieval")
    
    print("\nColBERT:")
    print("  ✓ Token-level matching")
    print("  ✓ Fine-grained similarity")
    print("  ✓ Interpretable (token matches)")
    print("  ✓ Better for exact phrase matching")


if __name__ == "__main__":
    main()

