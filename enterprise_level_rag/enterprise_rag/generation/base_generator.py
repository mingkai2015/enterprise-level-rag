"""Base generator for RAG responses."""

from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.generation.prompts import PromptManager
from enterprise_rag.utils.helpers import format_docs
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class BaseGenerator:
    """
    Base generator for producing RAG responses.
    
    This class handles the generation phase of RAG, taking retrieved
    documents and a question to produce a final answer.
    """
    
    def __init__(self, llm: LanguageModel):
        """
        Initialize the generator.
        
        Args:
            llm: Language model instance
        """
        self.llm = llm
        self.prompt_manager = PromptManager()
        logger.info("Initialized BaseGenerator")
    
    def generate(
        self,
        question: str,
        documents: List[Document],
        prompt_template: str = None
    ) -> str:
        """
        Generate an answer based on retrieved documents.
        
        Args:
            question: User question
            documents: Retrieved documents
            prompt_template: Optional custom prompt template
            
        Returns:
            Generated answer
        """
        logger.info("Generating response")
        
        # Format documents
        context = format_docs(documents)
        
        # Get prompt
        if prompt_template:
            from langchain_core.prompts import ChatPromptTemplate
            prompt = ChatPromptTemplate.from_template(prompt_template)
        else:
            prompt = self.prompt_manager.get_basic_rag_prompt()
        
        # Create chain
        chain = prompt | self.llm.llm | StrOutputParser()
        
        # Generate
        response = chain.invoke({
            "context": context,
            "question": question
        })
        
        logger.info("Response generated")
        return response
    
    def generate_with_context(
        self,
        question: str,
        context: str,
        additional_context: Dict[str, Any] = None
    ) -> str:
        """
        Generate an answer with pre-formatted context.
        
        Args:
            question: User question
            context: Pre-formatted context string
            additional_context: Additional context variables
            
        Returns:
            Generated answer
        """
        prompt = self.prompt_manager.get_basic_rag_prompt()
        chain = prompt | self.llm.llm | StrOutputParser()
        
        input_dict = {
            "context": context,
            "question": question
        }
        
        if additional_context:
            input_dict.update(additional_context)
        
        return chain.invoke(input_dict)

