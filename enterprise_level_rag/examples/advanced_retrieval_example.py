"""
Example: Advanced Retrieval Techniques (CRAG & Self-RAG)

This example demonstrates:
1. CRAG: Corrective RAG with relevance assessment (Part 16)
2. Self-RAG: Self-reflective RAG (Part 17)
"""

import os
from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.core.vector_store import VectorStoreManager
from enterprise_rag.indexing.base_indexer import BaseIndexer
from enterprise_rag.retrieval.base_retriever import BaseRetriever
from enterprise_rag.retrieval.crag import CRAGRetriever
from enterprise_rag.retrieval.self_rag import SelfRAGRetriever
from langchain_core.documents import Document


def main():
    # Configuration
    settings = Settings(
        model_provider="ollama",  # or "openai"
        ollama_model="qwen3-coder:30b",
        ollama_embedding_model="nomic-embed-text",
        chroma_collection_name="advanced_retrieval_demo"
    )
    
    # Initialize components
    embedding_model = EmbeddingModel(settings)
    llm = LanguageModel(settings, temperature=0)
    vector_store = VectorStoreManager(settings, embedding_model)
    
    # Sample documents
    documents = [
        Document(
            page_content="Python is a high-level programming language created by Guido van Rossum in 1991.",
            metadata={"source": "python_doc", "topic": "programming"}
        ),
        Document(
            page_content="Machine learning is a subset of AI that enables systems to learn from data.",
            metadata={"source": "ml_doc", "topic": "AI"}
        ),
        Document(
            page_content="RAG combines retrieval and generation for more accurate LLM responses.",
            metadata={"source": "rag_doc", "topic": "AI"}
        ),
        Document(
            page_content="Natural language processing helps computers understand human language.",
            metadata={"source": "nlp_doc", "topic": "AI"}
        ),
    ]
    
    # Index documents
    print("Indexing documents...")
    indexer = BaseIndexer(settings, embedding_model, vector_store)
    indexer.index_documents(documents)
    
    # Create base retriever
    base_retriever = BaseRetriever(settings, vector_store)
    
    print("=" * 80)
    print("Part 16: CRAG - Corrective RAG")
    print("=" * 80)
    
    # Test CRAG
    crag = CRAGRetriever(
        settings,
        llm,
        base_retriever,
        enable_web_search=False
    )
    
    # Test 1: Relevant query
    print("\n📌 Test 1: Relevant query")
    query1 = "What is Python programming language?"
    print(f"Query: {query1}")
    
    result1 = crag.retrieve(query1, k=3)
    
    print(f"\nDecision: {result1['decision'].value}")
    print(f"Corrective action: {result1['corrective_action']}")
    print(f"Documents retrieved: {len(result1['documents'])}")
    print(f"Documents filtered: {result1['num_filtered']}")
    
    if result1['documents']:
        print("\nTop document:")
        print(f"  {result1['documents'][0].page_content}")
    
    # Test 2: Potentially irrelevant query
    print("\n📌 Test 2: Less relevant query")
    query2 = "What is the weather forecast?"
    print(f"Query: {query2}")
    
    result2 = crag.retrieve(query2, k=3)
    
    print(f"\nDecision: {result2['decision'].value}")
    print(f"Corrective action: {result2['corrective_action']}")
    print(f"Documents retrieved: {len(result2['documents'])}")
    
    print("\n" + "=" * 80)
    print("Part 17: Self-RAG - Self-Reflective RAG")
    print("=" * 80)
    
    # Test Self-RAG
    self_rag = SelfRAGRetriever(
        settings,
        llm,
        base_retriever,
        max_retries=2
    )
    
    # Test 1: Query that needs retrieval
    print("\n📌 Test 1: Factual query (needs retrieval)")
    query3 = "What is RAG in AI?"
    print(f"Query: {query3}")
    
    result3 = self_rag.query(query3, k=3)
    
    print(f"\nRetrieved: {result3['retrieved']}")
    print(f"Answer: {result3['answer'][:200]}...")
    
    print("\nReflections:")
    for key, value in result3['reflections'].items():
        print(f"  {key}: {value}")
    
    if result3['documents']:
        print(f"\nUsed {len(result3['documents'])} documents")
    
    # Test 2: Conversational query
    print("\n📌 Test 2: Conversational query (may not need retrieval)")
    query4 = "Hello, how are you?"
    print(f"Query: {query4}")
    
    result4 = self_rag.query(query4)
    
    print(f"\nRetrieved: {result4['retrieved']}")
    print(f"Answer: {result4['answer'][:200]}...")
    
    print("\n" + "=" * 80)
    print("Comparison: CRAG vs Self-RAG")
    print("=" * 80)
    
    print("\nCRAG (Corrective RAG):")
    print("  ✓ Assesses document relevance")
    print("  ✓ Takes corrective actions")
    print("  ✓ Can trigger web search")
    print("  ✓ Refines knowledge strips")
    print("  ✓ Focus: Document quality")
    
    print("\nSelf-RAG (Self-Reflective RAG):")
    print("  ✓ Decides if retrieval is needed")
    print("  ✓ Checks document relevance")
    print("  ✓ Detects hallucinations")
    print("  ✓ Validates answer usefulness")
    print("  ✓ Focus: Generation quality")
    
    print("\n" + "=" * 80)
    print("Use Cases")
    print("=" * 80)
    
    print("\nUse CRAG when:")
    print("  • Document quality is uncertain")
    print("  • Need fallback mechanisms")
    print("  • Want automatic correction")
    
    print("\nUse Self-RAG when:")
    print("  • Want to minimize unnecessary retrieval")
    print("  • Need answer quality assurance")
    print("  • Want self-correction capability")


if __name__ == "__main__":
    main()

