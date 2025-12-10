"""Base indexer for document indexing."""

from typing import List
from langchain_core.documents import Document
from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.vector_store import VectorStoreManager
from enterprise_rag.indexing.loaders import DocumentLoader
from enterprise_rag.indexing.splitters import TextSplitterManager
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class BaseIndexer:
    """
    Base indexer for standard document indexing workflow.
    
    This class orchestrates the complete indexing pipeline:
    1. Load documents
    2. Split into chunks
    3. Embed chunks
    4. Store in vector database
    """
    
    def __init__(
        self,
        settings: Settings,
        embedding_model: EmbeddingModel,
        vector_store: VectorStoreManager,
        text_splitter: TextSplitterManager
    ):
        """
        Initialize the base indexer.
        
        Args:
            settings: Application settings
            embedding_model: Embedding model instance
            vector_store: Vector store manager instance
            text_splitter: Text splitter instance
        """
        self.settings = settings
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.text_splitter = text_splitter
        self.loader = DocumentLoader()
        
        logger.info("Initialized BaseIndexer")
    
    def index_documents(self, documents: List[Document]) -> List[str]:
        """
        Index a list of documents.
        
        Args:
            documents: Documents to index
            
        Returns:
            List of document IDs
        """
        logger.info(f"Starting indexing of {len(documents)} documents")
        
        # Split documents
        splits = self.text_splitter.split_documents(documents)
        logger.info(f"Split into {len(splits)} chunks")
        
        # Add to vector store
        doc_ids = self.vector_store.add_documents(splits)
        logger.info(f"Indexed {len(doc_ids)} document chunks")
        
        return doc_ids
    
    def index_from_texts(self, texts: List[str]) -> List[str]:
        """
        Index from raw text strings.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of document IDs
        """
        documents = self.loader.from_texts(texts)
        return self.index_documents(documents)
    
    def index_from_web(self, urls: List[str]) -> List[str]:
        """
        Index documents from web URLs.
        
        Args:
            urls: List of URLs to index
            
        Returns:
            List of document IDs
        """
        documents = self.loader.from_web(urls)
        return self.index_documents(documents)

