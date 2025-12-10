"""RAG-Fusion transformation (Part 6)."""

from typing import List
from langchain_core.output_parsers import StrOutputParser
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.generation.prompts import PromptManager
from enterprise_rag.config.constants import RAG_FUSION_QUERY_COUNT
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class RAGFusionTransformer:
    """
    RAG-Fusion transformer for generating related queries.
    
    This transformer generates multiple related search queries that
    will be used together with reciprocal rank fusion for improved
    retrieval results.
    
    Based on RAG from Scratch Part 6.
    """
    
    def __init__(self, llm: LanguageModel, count: int = RAG_FUSION_QUERY_COUNT):
        """
        Initialize the RAG-Fusion transformer.
        
        Args:
            llm: Language model instance
            count: Number of related queries to generate
        """
        self.llm = llm
        self.count = count
        self.prompt = PromptManager.get_rag_fusion_prompt(count)
        
        # Create generation chain
        self.chain = (
            self.prompt
            | self.llm.llm
            | StrOutputParser()
            | (lambda x: x.split("\n"))
        )
        
        logger.info(f"Initialized RAGFusionTransformer (count={count})")
    
    def transform(self, question: str) -> List[str]:
        """
        Transform a question into related queries.
        
        Args:
            question: Original user question
            
        Returns:
            List of related query formulations
        """
        logger.info(f"Generating {self.count} related queries for fusion")
        
        queries = self.chain.invoke({"question": question})
        
        # Filter empty strings and clean up
        queries = [q.strip() for q in queries if q.strip()]
        
        logger.info(f"Generated {len(queries)} fusion queries")
        return queries

