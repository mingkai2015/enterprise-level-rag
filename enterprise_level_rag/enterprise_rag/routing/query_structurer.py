"""Query structuring for metadata filtering (Part 11)."""

import datetime
from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class StructuredQuery(BaseModel):
    """Structured query with metadata filters."""
    
    content_search: str = Field(
        ...,
        description="Main search query for content"
    )
    
    category: Optional[str] = Field(
        None,
        description="Category filter"
    )
    
    min_date: Optional[datetime.date] = Field(
        None,
        description="Minimum date filter (inclusive)"
    )
    
    max_date: Optional[datetime.date] = Field(
        None,
        description="Maximum date filter (exclusive)"
    )
    
    tags: Optional[list[str]] = Field(
        None,
        description="Tags to filter by"
    )
    
    def to_filter_dict(self) -> dict:
        """
        Convert to vector store filter dictionary.
        
        Returns:
            Filter dictionary for vector store
        """
        filters = {}
        
        if self.category:
            filters["category"] = self.category
        
        if self.min_date:
            filters["date"] = {"$gte": self.min_date.isoformat()}
        
        if self.max_date:
            if "date" in filters:
                filters["date"]["$lt"] = self.max_date.isoformat()
            else:
                filters["date"] = {"$lt": self.max_date.isoformat()}
        
        if self.tags:
            filters["tags"] = {"$in": self.tags}
        
        return filters
    
    def pretty_print(self) -> None:
        """Print structured query in readable format."""
        print("Structured Query:")
        print(f"  Content: {self.content_search}")
        if self.category:
            print(f"  Category: {self.category}")
        if self.min_date:
            print(f"  Min Date: {self.min_date}")
        if self.max_date:
            print(f"  Max Date: {self.max_date}")
        if self.tags:
            print(f"  Tags: {self.tags}")


class QueryStructurer:
    """
    Query structurer for converting natural language to structured queries.
    
    This class converts natural language questions into structured queries
    with metadata filters for more precise retrieval.
    
    Based on RAG from Scratch Part 11.
    """
    
    def __init__(self, llm: LanguageModel):
        """
        Initialize the query structurer.
        
        Args:
            llm: Language model instance
        """
        self.llm = llm
        
        # Create structured LLM
        self.structured_llm = llm.with_structured_output(StructuredQuery)
        
        # Create prompt
        system = """You are an expert at converting user questions into structured database queries.
        
Analyze the question and extract:
1. The main content search query
2. Any category filters
3. Date range filters
4. Tag filters

Be precise and only extract filters that are explicitly mentioned."""
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "{question}"),
        ])
        
        # Create chain
        self.chain = self.prompt | self.structured_llm
        
        logger.info("Initialized QueryStructurer")
    
    def structure(self, question: str) -> StructuredQuery:
        """
        Convert a question to a structured query.
        
        Args:
            question: Natural language question
            
        Returns:
            Structured query with filters
        """
        logger.info("Structuring query")
        
        structured_query = self.chain.invoke({"question": question})
        
        logger.info(f"Structured query: {structured_query.content_search}")
        return structured_query

