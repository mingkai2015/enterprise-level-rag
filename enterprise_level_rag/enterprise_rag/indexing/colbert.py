"""
ColBERT: Contextualized Late Interaction over BERT

Part 14: ColBERT implements token-level embeddings with late interaction
for fine-grained retrieval.

Paper: https://arxiv.org/abs/2004.12832
"""

from typing import List, Optional, Tuple, Dict
try:
    import numpy as np
except ImportError:
    np = None
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class ColBERTRetriever:
    """
    ColBERT-style retriever with late interaction.
    
    Unlike traditional dense retrieval (single vector per document),
    ColBERT uses:
    1. Token-level embeddings for both query and documents
    2. Late interaction: MaxSim between query and document tokens
    3. Fine-grained matching at token level
    
    Note: This is a simplified implementation using standard embeddings.
    For production, use the official ColBERT library.
    """
    
    def __init__(
        self,
        settings: Settings,
        embedding_model: Embeddings,
    ):
        """
        Initialize ColBERT retriever.
        
        Args:
            settings: Configuration settings
            embedding_model: Embedding model for token embeddings
        """
        self.settings = settings
        self.embedding_model = embedding_model
        
        # Storage for documents and their token embeddings
        self.documents: List[Document] = []
        self.doc_token_embeddings: List[List[List[float]]] = []
        
        logger.info("Initialized ColBERT retriever (simplified)")
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization (word-level).
        
        In real ColBERT, uses WordPiece tokenization.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        # Simple word tokenization
        tokens = text.split()
        # Limit token length
        max_tokens = 128
        return tokens[:max_tokens]
    
    def _embed_tokens(self, tokens: List[str]) -> List[List[float]]:
        """
        Get embeddings for each token.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of embedding vectors
        """
        if not tokens:
            return []
        
        # For simplicity, embed each token individually
        # In real ColBERT, uses BERT contextual embeddings
        try:
            embeddings = self.embedding_model.embed_documents(tokens)
            return embeddings
        except Exception as e:
            logger.warning(f"Token embedding failed: {e}")
            # Fallback: use dummy embeddings
            dim = 768
            return [[0.0] * dim for _ in tokens]
    
    def index_documents(self, documents: List[Document]) -> None:
        """
        Index documents with token-level embeddings.
        
        Args:
            documents: Documents to index
        """
        logger.info(f"Indexing {len(documents)} documents with ColBERT")
        
        self.documents = documents
        self.doc_token_embeddings = []
        
        for doc in documents:
            # Tokenize
            tokens = self._tokenize(doc.page_content)
            
            # Get token embeddings
            token_embs = self._embed_tokens(tokens)
            
            self.doc_token_embeddings.append(token_embs)
        
        logger.info(f"Indexed {len(documents)} documents with token embeddings")
    
    def _maxsim(
        self,
        query_token_embs: List[List[float]],
        doc_token_embs: List[List[float]]
    ) -> float:
        """
        Calculate MaxSim score between query and document.
        
        MaxSim: For each query token, find max similarity with any doc token,
        then sum over all query tokens.
        
        Args:
            query_token_embs: Query token embeddings
            doc_token_embs: Document token embeddings
            
        Returns:
            MaxSim score
        """
        if not query_token_embs or not doc_token_embs:
            return 0.0
        
        # Convert to numpy arrays
        Q = np.array(query_token_embs)  # (num_query_tokens, dim)
        D = np.array(doc_token_embs)    # (num_doc_tokens, dim)
        
        # Normalize
        Q_norm = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
        D_norm = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
        
        # Compute similarity matrix: (num_query_tokens, num_doc_tokens)
        sim_matrix = np.dot(Q_norm, D_norm.T)
        
        # For each query token, take max similarity with any doc token
        max_sims = np.max(sim_matrix, axis=1)
        
        # Sum over query tokens
        maxsim_score = np.sum(max_sims)
        
        return float(maxsim_score)
    
    def retrieve(
        self,
        query: str,
        k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve documents using ColBERT late interaction.
        
        Args:
            query: Query string
            k: Number of documents to retrieve
            
        Returns:
            List of (document, score) tuples
        """
        if not self.documents:
            logger.warning("No documents indexed")
            return []
        
        # Tokenize and embed query
        query_tokens = self._tokenize(query)
        query_token_embs = self._embed_tokens(query_tokens)
        
        if not query_token_embs:
            logger.warning("Failed to embed query tokens")
            return []
        
        # Calculate MaxSim with each document
        scores = []
        for doc_idx, doc_token_embs in enumerate(self.doc_token_embeddings):
            score = self._maxsim(query_token_embs, doc_token_embs)
            scores.append((doc_idx, score))
        
        # Sort by score (descending)
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # Get top-k
        top_k_results = []
        for doc_idx, score in scores[:k]:
            doc = self.documents[doc_idx]
            top_k_results.append((doc, score))
        
        logger.debug(f"Retrieved {len(top_k_results)} docs with ColBERT MaxSim")
        return top_k_results
    
    def retrieve_documents(self, query: str, k: int = 5) -> List[Document]:
        """
        Retrieve documents (without scores).
        
        Args:
            query: Query string
            k: Number of documents
            
        Returns:
            List of documents
        """
        results = self.retrieve(query, k)
        return [doc for doc, score in results]
    
    def explain_retrieval(
        self,
        query: str,
        doc_idx: int
    ) -> Dict:
        """
        Explain retrieval for a specific document.
        
        Shows which query tokens matched which document tokens.
        
        Args:
            query: Query string
            doc_idx: Document index
            
        Returns:
            Explanation dictionary
        """
        if doc_idx >= len(self.documents):
            return {}
        
        # Get tokens
        query_tokens = self._tokenize(query)
        doc_tokens = self._tokenize(self.documents[doc_idx].page_content)
        
        # Get embeddings
        query_token_embs = self._embed_tokens(query_tokens)
        doc_token_embs = self.doc_token_embeddings[doc_idx]
        
        if not query_token_embs or not doc_token_embs:
            return {}
        
        # Compute similarity matrix
        Q = np.array(query_token_embs)
        D = np.array(doc_token_embs)
        Q_norm = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
        D_norm = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
        sim_matrix = np.dot(Q_norm, D_norm.T)
        
        # For each query token, find best matching doc token
        matches = []
        for i, q_token in enumerate(query_tokens):
            best_doc_idx = np.argmax(sim_matrix[i])
            best_score = sim_matrix[i, best_doc_idx]
            matches.append({
                "query_token": q_token,
                "matched_doc_token": doc_tokens[best_doc_idx] if best_doc_idx < len(doc_tokens) else "N/A",
                "similarity": float(best_score)
            })
        
        maxsim_score = self._maxsim(query_token_embs, doc_token_embs)
        
        return {
            "document_idx": doc_idx,
            "maxsim_score": maxsim_score,
            "num_query_tokens": len(query_tokens),
            "num_doc_tokens": len(doc_tokens),
            "token_matches": matches
        }

