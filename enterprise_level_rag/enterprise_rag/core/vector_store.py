"""Vector store management."""

from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreManager:
    """
    Manager for vector store operations.
    
    This class handles vector store initialization, document indexing,
    and similarity search operations.
    """
    
    def __init__(
        self,
        settings: Settings,
        embedding_model: EmbeddingModel,
        collection_name: Optional[str] = None
    ):
        """
        Initialize the vector store manager.
        
        Args:
            settings: Application settings
            embedding_model: Embedding model instance
            collection_name: Optional custom collection name
        """
        self.settings = settings
        self.embedding_model = embedding_model
        self.collection_name = collection_name or settings.chroma_collection_name
        
        logger.info(f"Initializing vector store: {self.collection_name}")
        
        self._vectorstore: Optional[Chroma] = None
    
    def initialize(self, documents: Optional[List[Document]] = None) -> None:
        """
        Initialize the vector store.
        
        Args:
            documents: Optional initial documents to index
        """
        if documents:
            logger.info(f"Creating vector store with {len(documents)} documents")
            self._vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embedding_model.embeddings,
                collection_name=self.collection_name,
                persist_directory=self.settings.chroma_persist_directory
            )
        else:
            logger.info("Creating empty vector store")
            self._vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model.embeddings,
                persist_directory=self.settings.chroma_persist_directory
            )
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: Documents to add
            
        Returns:
            List of document IDs
        """
        if self._vectorstore is None:
            self.initialize(documents)
            return []
        
        logger.info(f"Adding {len(documents)} documents to vector store")
        return self._vectorstore.add_documents(documents)
    
    def similarity_search(
        self,
        query: str,
        k: Optional[int] = None,
        filter: Optional[dict] = None
    ) -> List[Document]:
        """
        Perform similarity search.
        
        Args:
            query: Query text
            k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of similar documents
        """
        if self._vectorstore is None:
            raise ValueError("Vector store not initialized")
        
        k = k or self.settings.top_k
        logger.info(f"Performing similarity search (k={k})")
        
        return self._vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter
        )
    
    def similarity_search_with_score(
        self,
        query: str,
        k: Optional[int] = None,
        filter: Optional[dict] = None
    ) -> List[tuple[Document, float]]:
        """
        Perform similarity search with scores.
        
        Args:
            query: Query text
            k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of (document, score) tuples
        """
        if self._vectorstore is None:
            raise ValueError("Vector store not initialized")
        
        k = k or self.settings.top_k
        
        return self._vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter
        )
    
    def as_retriever(self, **kwargs):
        """
        Get a retriever interface to the vector store.
        
        Args:
            **kwargs: Additional arguments for retriever configuration
            
        Returns:
            VectorStoreRetriever instance
        """
        if self._vectorstore is None:
            raise ValueError("Vector store not initialized")
        
        search_kwargs = kwargs.get("search_kwargs", {})
        if "k" not in search_kwargs:
            search_kwargs["k"] = self.settings.top_k
        kwargs["search_kwargs"] = search_kwargs
        
        return self._vectorstore.as_retriever(**kwargs)
    
    @property
    def vectorstore(self) -> VectorStore:
        """Get the underlying vector store."""
        if self._vectorstore is None:
            raise ValueError("Vector store not initialized")
        return self._vectorstore

