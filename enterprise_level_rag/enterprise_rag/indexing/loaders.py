"""Document loaders for various sources."""

from typing import List, Optional
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """
    Unified document loader supporting multiple sources.
    
    This class provides a consistent interface for loading documents
    from various sources like web pages, files, etc.
    """
    
    @staticmethod
    def from_web(
        urls: List[str],
        parse_only_classes: Optional[List[str]] = None
    ) -> List[Document]:
        """
        Load documents from web URLs.
        
        Args:
            urls: List of URLs to load
            parse_only_classes: Optional list of CSS classes to parse
            
        Returns:
            List of loaded documents
        """
        logger.info(f"Loading {len(urls)} web documents")
        
        bs_kwargs = {}
        if parse_only_classes:
            bs_kwargs["parse_only"] = bs4.SoupStrainer(
                class_=tuple(parse_only_classes)
            )
        
        loader = WebBaseLoader(
            web_paths=tuple(urls),
            bs_kwargs=bs_kwargs if bs_kwargs else {}
        )
        
        docs = loader.load()
        logger.info(f"Loaded {len(docs)} documents from web")
        return docs
    
    @staticmethod
    def from_texts(
        texts: List[str],
        metadatas: Optional[List[dict]] = None
    ) -> List[Document]:
        """
        Create documents from text strings.
        
        Args:
            texts: List of text strings
            metadatas: Optional list of metadata dicts
            
        Returns:
            List of Document objects
        """
        logger.info(f"Creating {len(texts)} documents from texts")
        
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if len(texts) != len(metadatas):
            raise ValueError("Number of texts must match number of metadatas")
        
        return [
            Document(page_content=text, metadata=metadata)
            for text, metadata in zip(texts, metadatas)
        ]
    
    @staticmethod
    def from_text(text: str, metadata: Optional[dict] = None) -> Document:
        """
        Create a single document from text.
        
        Args:
            text: Text content
            metadata: Optional metadata dict
            
        Returns:
            Document object
        """
        return Document(
            page_content=text,
            metadata=metadata or {}
        )

