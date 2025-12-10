"""Base retriever for document retrieval."""

from typing import List, Optional
from langchain_core.documents import Document
from enterprise_rag.core.vector_store import VectorStoreManager
from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class BaseRetriever:
    """
    Base retriever for document retrieval operations.
    
    This class provides standard retrieval functionality with
    various search strategies.
    """
    
    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStoreManager
    ):
        """
        Initialize the retriever.
        
        Args:
            settings: Application settings
            vector_store: Vector store manager
        """
        self.settings = settings
        self.vector_store = vector_store
        logger.info("Initialized BaseRetriever")
    
    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        filter: Optional[dict] = None
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            filter: Optional metadata filter
            
        Returns:
            List of relevant documents
        """
        k = k or self.settings.top_k
        logger.info(f"Retrieving documents (k={k})")
        
        documents = self.vector_store.similarity_search(
            query=query,
            k=k,
            filter=filter
        )
        
        logger.info(f"Retrieved {len(documents)} documents")
        return documents
    
    def retrieve_with_scores(
        self,
        query: str,
        k: Optional[int] = None,
        filter: Optional[dict] = None
    ) -> List[tuple[Document, float]]:
        """
        Retrieve documents with similarity scores.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            filter: Optional metadata filter
            
        Returns:
            List of (document, score) tuples
        """
        k = k or self.settings.top_k
        logger.info(f"Retrieving documents with scores (k={k})")
        
        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter
        )
        
        logger.info(f"Retrieved {len(results)} documents with scores")
        return results
    
    def retrieve_multiple_queries(
        self,
        queries: List[str],
        k: Optional[int] = None
    ) -> List[List[Document]]:
        """
        Retrieve documents for multiple queries.
        
        Args:
            queries: List of query texts
            k: Number of documents per query
            
        Returns:
            List of document lists (one per query)
        """
        logger.info(f"Retrieving documents for {len(queries)} queries")
        
        all_results = []
        for query in queries:
            results = self.retrieve(query, k=k)
            all_results.append(results)
        
        return all_results

