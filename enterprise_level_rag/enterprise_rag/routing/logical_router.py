"""Logical routing using function calling (Part 10)."""

from typing import Literal, Callable, Dict, Any
from pydantic import BaseModel, Field
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class RouteQuery(BaseModel):
    """Route classification for queries."""
    
    datasource: Literal["general", "technical", "business"] = Field(
        ...,
        description="Choose which datasource would be most relevant for answering the question"
    )


class LogicalRouter:
    """
    Logical router using LLM function calling.
    
    This router uses structured output from LLMs to classify queries
    and route them to appropriate handlers.
    
    Based on RAG from Scratch Part 10.
    """
    
    def __init__(self, llm: LanguageModel):
        """
        Initialize the logical router.
        
        Args:
            llm: Language model instance
        """
        self.llm = llm
        self.routes: Dict[str, Callable] = {}
        
        # Get structured LLM
        self.structured_llm = llm.with_structured_output(RouteQuery)
        
        logger.info("Initialized LogicalRouter")
    
    def register_route(self, name: str, handler: Callable) -> None:
        """
        Register a route handler.
        
        Args:
            name: Route name (must match datasource option)
            handler: Function to handle this route
        """
        self.routes[name] = handler
        logger.info(f"Registered route: {name}")
    
    def route(self, question: str) -> str:
        """
        Route a question to the appropriate handler.
        
        Args:
            question: User question
            
        Returns:
            Datasource classification
        """
        logger.info("Routing question")
        
        # Create routing prompt
        from langchain_core.prompts import ChatPromptTemplate
        
        system = """You are an expert at routing user questions to the appropriate data source.
        
Based on the type of question, route it to the most relevant data source:
- general: General knowledge questions
- technical: Technical or programming questions  
- business: Business or domain-specific questions"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "{question}"),
        ])
        
        # Create routing chain
        router = prompt | self.structured_llm
        
        # Route
        result = router.invoke({"question": question})
        
        logger.info(f"Routed to: {result.datasource}")
        return result.datasource
    
    def route_and_execute(self, question: str, **kwargs) -> Any:
        """
        Route a question and execute the appropriate handler.
        
        Args:
            question: User question
            **kwargs: Additional arguments to pass to handler
            
        Returns:
            Result from the handler
        """
        datasource = self.route(question)
        
        if datasource not in self.routes:
            raise ValueError(f"No handler registered for route: {datasource}")
        
        handler = self.routes[datasource]
        logger.info(f"Executing handler for route: {datasource}")
        
        return handler(question, **kwargs)

