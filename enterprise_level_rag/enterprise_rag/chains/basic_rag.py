"""Basic RAG chain implementation."""

from typing import List, Optional
from langchain_core.documents import Document
from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.core.vector_store import VectorStoreManager
from enterprise_rag.indexing.loaders import DocumentLoader
from enterprise_rag.indexing.splitters import TextSplitterManager
from enterprise_rag.indexing.base_indexer import BaseIndexer
from enterprise_rag.retrieval.base_retriever import BaseRetriever
from enterprise_rag.generation.base_generator import BaseGenerator
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class BasicRAGChain:
    """
    Basic RAG chain implementing the standard RAG workflow.
    
    This chain provides the fundamental RAG functionality:
    1. Index documents
    2. Retrieve relevant documents
    3. Generate answer
    
    Data flow:
    Documents -> Indexer -> Vector Store
    Query -> Retriever -> Generator -> Answer
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize the basic RAG chain.
        
        Args:
            settings: Application settings (creates default if not provided)
        """
        self.settings = settings or Settings()
        
        logger.info("Initializing BasicRAGChain")
        
        # Initialize core components
        self.embedding_model = EmbeddingModel(self.settings)
        self.llm = LanguageModel(self.settings)
        self.vector_store = VectorStoreManager(
            self.settings,
            self.embedding_model
        )
        
        # Initialize indexing components
        self.text_splitter = TextSplitterManager(self.settings)
        self.indexer = BaseIndexer(
            self.settings,
            self.embedding_model,
            self.vector_store,
            self.text_splitter
        )
        
        # Initialize retrieval and generation
        self.retriever = BaseRetriever(self.settings, self.vector_store)
        self.generator = BaseGenerator(self.llm)
        
        self._is_indexed = False
        
        logger.info("BasicRAGChain initialized successfully")
    
    def index_documents(self, documents: List[Document]) -> List[str]:
        """
        Index documents for retrieval.
        
        Args:
            documents: Documents to index
            
        Returns:
            List of document IDs
        """
        logger.info(f"Indexing {len(documents)} documents")
        doc_ids = self.indexer.index_documents(documents)
        self._is_indexed = True
        return doc_ids
    
    def index_from_texts(self, texts: List[str]) -> List[str]:
        """
        Index from raw text strings.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of document IDs
        """
        return self.indexer.index_from_texts(texts)
    
    def index_from_web(
        self,
        urls: List[str],
        parse_only_classes: Optional[List[str]] = None
    ) -> List[str]:
        """
        Index documents from web URLs.
        
        Args:
            urls: List of URLs to index
            parse_only_classes: Optional CSS classes to parse
            
        Returns:
            List of document IDs
        """
        loader = DocumentLoader()
        docs = loader.from_web(urls, parse_only_classes)
        return self.index_documents(docs)
    
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        if not self._is_indexed:
            logger.warning("No documents indexed yet")
        
        return self.retriever.retrieve(query, k=k)
    
    def generate(self, query: str, documents: List[Document]) -> str:
        """
        Generate an answer from documents.
        
        Args:
            query: Query text
            documents: Retrieved documents
            
        Returns:
            Generated answer
        """
        return self.generator.generate(query, documents)
    
    def query(self, question: str, k: Optional[int] = None) -> str:
        """
        Execute the complete RAG workflow.
        
        Args:
            question: User question
            k: Number of documents to retrieve
            
        Returns:
            Generated answer
        """
        logger.info(f"Processing query: {question}")
        
        # Retrieve
        documents = self.retrieve(question, k=k)
        logger.info(f"Retrieved {len(documents)} documents")
        
        # Generate
        answer = self.generate(question, documents)
        logger.info("Generated answer")
        
        return answer
    
    def query_with_sources(
        self,
        question: str,
        k: Optional[int] = None
    ) -> tuple[str, List[Document]]:
        """
        Execute RAG workflow and return answer with source documents.
        
        Args:
            question: User question
            k: Number of documents to retrieve
            
        Returns:
            Tuple of (answer, source_documents)
        """
        logger.info(f"Processing query with sources: {question}")
        
        # Retrieve
        documents = self.retrieve(question, k=k)
        
        # Generate
        answer = self.generate(question, documents)
        
        return answer, documents

