"""Multi-query transformation (Part 5)."""

from typing import List
from langchain_core.output_parsers import StrOutputParser
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.generation.prompts import PromptManager
from enterprise_rag.config.constants import MULTI_QUERY_COUNT
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class MultiQueryTransformer:
    """
    Multi-query transformer for generating multiple query perspectives.
    
    This transformer generates multiple versions of the user question
    from different perspectives to improve retrieval coverage.
    
    Based on RAG from Scratch Part 5.
    """
    
    def __init__(self, llm: LanguageModel, count: int = MULTI_QUERY_COUNT):
        """
        Initialize the multi-query transformer.
        
        Args:
            llm: Language model instance
            count: Number of alternative queries to generate
        """
        self.llm = llm
        self.count = count
        self.prompt = PromptManager.get_multi_query_prompt(count)
        
        # Create generation chain
        self.chain = (
            self.prompt
            | self.llm.llm
            | StrOutputParser()
            | (lambda x: x.split("\n"))
        )
        
        logger.info(f"Initialized MultiQueryTransformer (count={count})")
    
    def transform(self, question: str) -> List[str]:
        """
        Transform a question into multiple query perspectives.
        
        Args:
            question: Original user question
            
        Returns:
            List of alternative query formulations
        """
        logger.info(f"Generating {self.count} alternative queries")
        
        queries = self.chain.invoke({"question": question})
        
        # Filter empty strings and clean up
        queries = [q.strip() for q in queries if q.strip()]
        
        logger.info(f"Generated {len(queries)} queries")
        return queries

