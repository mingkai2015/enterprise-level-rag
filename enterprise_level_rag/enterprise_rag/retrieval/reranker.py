"""Document re-ranking utilities."""

from typing import List, Tuple
from langchain.load import dumps, loads
from langchain_core.documents import Document
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """
    Document re-ranker using Reciprocal Rank Fusion (RRF).
    
    This class implements RRF algorithm to combine and re-rank
    documents from multiple retrieval results.
    """
    
    def __init__(self, k: int = 60):
        """
        Initialize the reranker.
        
        Args:
            k: RRF parameter (default: 60)
        """
        self.k = k
        logger.info(f"Initialized Reranker (k={k})")
    
    def reciprocal_rank_fusion(
        self,
        results: List[List[Document]]
    ) -> List[Tuple[Document, float]]:
        """
        Apply Reciprocal Rank Fusion to multiple result lists.
        
        RRF formula: score = sum(1 / (rank + k)) for each occurrence
        
        Args:
            results: List of document lists from different retrievals
            
        Returns:
            List of (document, score) tuples sorted by score
        """
        logger.info(f"Applying RRF to {len(results)} result lists")
        
        # Initialize dictionary to hold fused scores
        fused_scores = {}
        
        # Iterate through each list of ranked documents
        for docs in results:
            # Iterate through each document with its rank
            for rank, doc in enumerate(docs):
                # Serialize document to use as key
                doc_str = dumps(doc)
                
                # Initialize score if not present
                if doc_str not in fused_scores:
                    fused_scores[doc_str] = 0
                
                # Update score using RRF formula
                fused_scores[doc_str] += 1 / (rank + self.k)
        
        # Sort documents by fused scores in descending order
        reranked_results = [
            (loads(doc), score)
            for doc, score in sorted(
                fused_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
        ]
        
        logger.info(f"Reranked to {len(reranked_results)} unique documents")
        return reranked_results
    
    def get_documents(
        self,
        reranked_results: List[Tuple[Document, float]],
        top_k: int = None
    ) -> List[Document]:
        """
        Extract documents from reranked results.
        
        Args:
            reranked_results: List of (document, score) tuples
            top_k: Optional limit on number of documents
            
        Returns:
            List of documents
        """
        docs = [doc for doc, _ in reranked_results]
        
        if top_k:
            docs = docs[:top_k]
        
        return docs
    
    def get_unique_documents(
        self,
        results: List[List[Document]]
    ) -> List[Document]:
        """
        Get unique documents from multiple result lists.
        
        Args:
            results: List of document lists
            
        Returns:
            List of unique documents
        """
        # Flatten and serialize
        flattened = [dumps(doc) for sublist in results for doc in sublist]
        
        # Get unique
        unique = list(set(flattened))
        
        # Deserialize
        return [loads(doc) for doc in unique]

