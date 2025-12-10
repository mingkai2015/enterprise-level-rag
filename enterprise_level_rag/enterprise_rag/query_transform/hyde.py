"""Hypothetical Document Embeddings - HyDE (Part 9)."""

from typing import List
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.generation.prompts import PromptManager
from enterprise_rag.retrieval.base_retriever import BaseRetriever
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class HyDETransformer:
    """
    HyDE (Hypothetical Document Embeddings) transformer.
    
    This transformer generates a hypothetical document that would answer
    the question, then uses that document for retrieval instead of the
    raw question. This can improve retrieval by matching document style.
    
    Based on RAG from Scratch Part 9.
    """
    
    def __init__(self, llm: LanguageModel):
        """
        Initialize the HyDE transformer.
        
        Args:
            llm: Language model instance
        """
        self.llm = llm
        self.prompt = PromptManager.get_hyde_prompt()
        
        # Create generation chain
        self.chain = (
            self.prompt
            | self.llm.llm
            | StrOutputParser()
        )
        
        logger.info("Initialized HyDETransformer")
    
    def generate_hypothetical_document(self, question: str) -> str:
        """
        Generate a hypothetical document for the question.
        
        Args:
            question: User question
            
        Returns:
            Hypothetical document text
        """
        logger.info("Generating hypothetical document")
        
        hyp_doc = self.chain.invoke({"question": question})
        
        logger.info(f"Generated hypothetical document ({len(hyp_doc)} chars)")
        return hyp_doc
    
    def retrieve_with_hyde(
        self,
        question: str,
        retriever: BaseRetriever,
        k: int = 5
    ) -> List[Document]:
        """
        Retrieve documents using HyDE approach.
        
        Args:
            question: Original question
            retriever: Document retriever
            k: Number of documents to retrieve
            
        Returns:
            Retrieved documents
        """
        # Generate hypothetical document
        hyp_doc = self.generate_hypothetical_document(question)
        
        # Retrieve using hypothetical document
        logger.info("Retrieving using hypothetical document")
        docs = retriever.retrieve(hyp_doc, k=k)
        
        logger.info(f"Retrieved {len(docs)} documents")
        return docs

