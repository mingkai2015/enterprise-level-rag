"""Text splitters for chunking documents."""

from typing import List, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class TextSplitterManager:
    """
    Manager for text splitting operations.
    
    This class handles document chunking with various strategies.
    """
    
    def __init__(
        self,
        settings: Settings,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ):
        """
        Initialize the text splitter.
        
        Args:
            settings: Application settings
            chunk_size: Optional custom chunk size
            chunk_overlap: Optional custom chunk overlap
        """
        self.settings = settings
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        logger.info(
            f"Initializing text splitter "
            f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: Documents to split
            
        Returns:
            List of document chunks
        """
        logger.info(f"Splitting {len(documents)} documents")
        splits = self._splitter.split_documents(documents)
        logger.info(f"Created {len(splits)} chunks")
        return splits
    
    def split_text(self, text: str) -> List[str]:
        """
        Split a single text into chunks.
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        return self._splitter.split_text(text)
    
    @classmethod
    def with_tiktoken(
        cls,
        settings: Settings,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> "TextSplitterManager":
        """
        Create a splitter that uses tiktoken for tokenization.
        
        Args:
            settings: Application settings
            chunk_size: Optional custom chunk size
            chunk_overlap: Optional custom chunk overlap
            
        Returns:
            TextSplitterManager with tiktoken splitter
        """
        instance = cls.__new__(cls)
        instance.settings = settings
        instance.chunk_size = chunk_size or settings.chunk_size
        instance.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        logger.info(
            f"Initializing tiktoken text splitter "
            f"(chunk_size={instance.chunk_size}, overlap={instance.chunk_overlap})"
        )
        
        instance._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=instance.chunk_size,
            chunk_overlap=instance.chunk_overlap
        )
        
        return instance

