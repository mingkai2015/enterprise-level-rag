"""Document storage for multi-vector retrieval."""

from typing import List, Dict, Optional
from langchain.storage import InMemoryByteStore
from langchain_core.documents import Document
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentStore:
    """
    Storage for parent documents in multi-vector retrieval.
    
    This store maintains the mapping between child chunks (stored in vector DB)
    and their parent documents (stored here).
    """
    
    def __init__(self):
        """Initialize the document store."""
        logger.info("Initializing document store")
        self._store = InMemoryByteStore()
        self._id_key = "doc_id"
    
    def add_documents(self, doc_ids: List[str], documents: List[Document]) -> None:
        """
        Add documents to the store.
        
        Args:
            doc_ids: List of document IDs
            documents: List of documents to store
        """
        if len(doc_ids) != len(documents):
            raise ValueError("Number of IDs must match number of documents")
        
        logger.info(f"Adding {len(documents)} documents to store")
        self._store.mset(list(zip(doc_ids, documents)))
    
    def get_documents(self, doc_ids: List[str]) -> List[Optional[Document]]:
        """
        Get documents by their IDs.
        
        Args:
            doc_ids: List of document IDs to retrieve
            
        Returns:
            List of documents (None for missing IDs)
        """
        return self._store.mget(doc_ids)
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """
        Get a single document by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document or None if not found
        """
        docs = self.get_documents([doc_id])
        return docs[0] if docs else None
    
    @property
    def id_key(self) -> str:
        """Get the ID key used for document metadata."""
        return self._id_key
    
    @property
    def store(self) -> InMemoryByteStore:
        """Get the underlying byte store."""
        return self._store

