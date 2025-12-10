"""Multi-representation indexing (Part 12)."""

import uuid
from typing import List
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from enterprise_rag.config.settings import Settings
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.core.vector_store import VectorStoreManager
from enterprise_rag.core.document_store import DocumentStore
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class MultiRepresentationIndexer:
    """
    Multi-representation indexer for advanced retrieval.
    
    This indexer creates summaries of documents and indexes the summaries
    while storing the full documents separately. This allows for more
    efficient retrieval based on summaries while maintaining access to
    full content.
    
    Based on RAG from Scratch Part 12.
    """
    
    def __init__(
        self,
        settings: Settings,
        embedding_model: EmbeddingModel,
        llm: LanguageModel,
        vector_store: VectorStoreManager,
        document_store: DocumentStore
    ):
        """
        Initialize the multi-representation indexer.
        
        Args:
            settings: Application settings
            embedding_model: Embedding model instance
            llm: Language model for generating summaries
            vector_store: Vector store for summary embeddings
            document_store: Store for full documents
        """
        self.settings = settings
        self.embedding_model = embedding_model
        self.llm = llm
        self.vector_store = vector_store
        self.document_store = document_store
        
        # Create summarization chain
        self.summary_prompt = ChatPromptTemplate.from_template(
            "Summarize the following document:\n\n{doc}"
        )
        self.summary_chain = (
            {"doc": lambda x: x.page_content}
            | self.summary_prompt
            | self.llm.llm
            | StrOutputParser()
        )
        
        logger.info("Initialized MultiRepresentationIndexer")
    
    def generate_summaries(self, documents: List[Document]) -> List[str]:
        """
        Generate summaries for documents.
        
        Args:
            documents: Documents to summarize
            
        Returns:
            List of summaries
        """
        logger.info(f"Generating summaries for {len(documents)} documents")
        
        # Batch process summaries
        summaries = self.summary_chain.batch(
            documents,
            {"max_concurrency": 5}
        )
        
        logger.info(f"Generated {len(summaries)} summaries")
        return summaries
    
    def index_documents(self, documents: List[Document]) -> List[str]:
        """
        Index documents with multi-representation approach.
        
        Args:
            documents: Documents to index
            
        Returns:
            List of document IDs
        """
        logger.info(f"Multi-representation indexing of {len(documents)} documents")
        
        # Generate summaries
        summaries = self.generate_summaries(documents)
        
        # Create unique IDs for each document
        doc_ids = [str(uuid.uuid4()) for _ in documents]
        
        # Create summary documents with doc_id in metadata
        summary_docs = [
            Document(
                page_content=summary,
                metadata={self.document_store.id_key: doc_id}
            )
            for doc_id, summary in zip(doc_ids, summaries)
        ]
        
        # Index summaries in vector store
        self.vector_store.add_documents(summary_docs)
        
        # Store full documents in document store
        self.document_store.add_documents(doc_ids, documents)
        
        logger.info(f"Indexed {len(doc_ids)} documents with summaries")
        return doc_ids
    
    def retrieve_full_documents(self, query: str, k: int = 5) -> List[Document]:
        """
        Retrieve full documents based on summary similarity.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            
        Returns:
            List of full documents
        """
        # Search summaries
        summary_docs = self.vector_store.similarity_search(query, k=k)
        
        # Extract doc_ids
        doc_ids = [
            doc.metadata.get(self.document_store.id_key)
            for doc in summary_docs
        ]
        
        # Retrieve full documents
        full_docs = self.document_store.get_documents(doc_ids)
        
        # Filter out None values
        return [doc for doc in full_docs if doc is not None]

