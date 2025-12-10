"""
Ollama Local Model Example

Demonstrates how to use local Ollama models (like Qwen) to run a RAG system.
No OpenAI API Key required!
"""

from enterprise_rag.chains.basic_rag import BasicRAGChain
from enterprise_rag.config.settings import Settings


def main():
    """Run RAG example using Ollama local models"""
    
    print("=" * 60)
    print("Ollama Local Model RAG Example")
    print("=" * 60)
    print()
    
    # Configure to use Ollama
    settings = Settings(
        model_provider="ollama",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen:latest",
        ollama_embedding_model="nomic-embed-text"
    )
    
    print("✓ Configuration:")
    print(f"  - Model Provider: {settings.model_provider}")
    print(f"  - LLM Model: {settings.ollama_model}")
    print(f"  - Embedding Model: {settings.ollama_embedding_model}")
    print(f"  - Ollama URL: {settings.ollama_base_url}")
    print()
    
    # Create RAG chain
    print("1. Initializing RAG system...")
    chain = BasicRAGChain(settings)
    print("   ✓ Initialized (using local Ollama models)")
    print()
    
    # Prepare sample documents
    documents_text = [
        """
        Large Language Models (LLM) are deep learning models that learn statistical patterns
        and semantic representations through pre-training on large-scale text data.
        They can understand and generate human language, performing various natural language processing tasks.
        """,
        """
        Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval
        and text generation. It first retrieves relevant documents from a knowledge base,
        then provides these documents as context to the language model to generate more accurate
        and well-grounded answers.
        """,
        """
        Vector databases are database systems specifically designed for storing and retrieving
        high-dimensional vectors. In RAG systems, documents are converted to vector representations
        and stored in vector databases, enabling fast retrieval of the most relevant documents
        through vector similarity computation.
        """,
        """
        Qwen is a large language model series developed by Alibaba.
        It supports multiple languages including Chinese and English, and can perform tasks
        such as text generation, question answering, and code generation.
        Qwen models can be run locally through Ollama.
        """,
    ]
    
    # Index documents
    print("2. Indexing documents...")
    doc_ids = chain.index_from_texts(documents_text)
    print(f"   ✓ Indexed {len(doc_ids)} document chunks")
    print()
    
    # Test queries
    print("3. Testing queries...")
    print("-" * 60)
    
    questions = [
        "What is a large language model?",
        "How does RAG technology work?",
        "What is the role of vector databases?",
        "What are the features of Qwen models?",
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\nQuestion {i}: {question}")
        
        try:
            # Query and get answer
            answer, sources = chain.query_with_sources(question, k=2)
            
            print(f"Answer: {answer}")
            print(f"Sources: Used {len(sources)} relevant documents")
            
            # Display retrieved documents
            if sources:
                print("Retrieved document fragments:")
                for j, doc in enumerate(sources, 1):
                    content = doc.page_content.strip()[:100]
                    print(f"  {j}. {content}...")
        
        except Exception as e:
            print(f"❌ Query failed: {e}")
            print("Please ensure Ollama is running and models are downloaded")
        
        print("-" * 60)
    
    print("\n" + "=" * 60)
    print("Ollama Example Completed!")
    print("=" * 60)
    print()
    print("💡 Tips:")
    print("  - If errors occur, check if Ollama is running: ollama list")
    print("  - Ensure models are installed: ollama pull qwen:latest")
    print("  - Ensure embedding model is installed: ollama pull nomic-embed-text")
    print("  - Ollama service URL: http://localhost:11434")


if __name__ == "__main__":
    main()

