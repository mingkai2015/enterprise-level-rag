"""Step-back prompting (Part 8)."""

from typing import List
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.generation.prompts import PromptManager
from enterprise_rag.retrieval.base_retriever import BaseRetriever
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class StepBackTransformer:
    """
    Step-back transformer for generating broader questions.
    
    This transformer generates a more generic "step-back" question
    that is easier to answer and provides better context.
    
    Based on RAG from Scratch Part 8.
    """
    
    def __init__(self, llm: LanguageModel):
        """
        Initialize the step-back transformer.
        
        Args:
            llm: Language model instance
        """
        self.llm = llm
        self.prompt = PromptManager.get_step_back_prompt()
        
        # Create generation chain
        self.chain = (
            self.prompt
            | self.llm.llm
            | StrOutputParser()
        )
        
        logger.info("Initialized StepBackTransformer")
    
    def generate_step_back_question(self, question: str) -> str:
        """
        Generate a step-back question.
        
        Args:
            question: Original specific question
            
        Returns:
            More generic step-back question
        """
        logger.info("Generating step-back question")
        
        step_back_q = self.chain.invoke({"question": question})
        
        logger.info(f"Step-back question: {step_back_q}")
        return step_back_q
    
    def retrieve_with_step_back(
        self,
        question: str,
        retriever: BaseRetriever,
        k: int = 5
    ) -> tuple[List[Document], List[Document]]:
        """
        Retrieve documents using both original and step-back questions.
        
        Args:
            question: Original question
            retriever: Document retriever
            k: Number of documents to retrieve
            
        Returns:
            Tuple of (normal_context_docs, step_back_context_docs)
        """
        # Generate step-back question
        step_back_q = self.generate_step_back_question(question)
        
        # Retrieve for both questions
        logger.info("Retrieving for original question")
        normal_docs = retriever.retrieve(question, k=k)
        
        logger.info("Retrieving for step-back question")
        step_back_docs = retriever.retrieve(step_back_q, k=k)
        
        return normal_docs, step_back_docs
    
    def generate_answer_with_step_back(
        self,
        question: str,
        normal_docs: List[Document],
        step_back_docs: List[Document]
    ) -> str:
        """
        Generate answer using both normal and step-back context.
        
        Args:
            question: Original question
            normal_docs: Documents from normal retrieval
            step_back_docs: Documents from step-back retrieval
            
        Returns:
            Generated answer
        """
        logger.info("Generating answer with step-back context")
        
        # Format contexts
        normal_context = "\n\n".join([doc.page_content for doc in normal_docs])
        step_back_context = "\n\n".join([doc.page_content for doc in step_back_docs])
        
        # Get response prompt
        response_prompt = PromptManager.get_step_back_response_prompt()
        
        # Create chain
        chain = response_prompt | self.llm.llm | StrOutputParser()
        
        # Generate answer
        answer = chain.invoke({
            "question": question,
            "normal_context": normal_context,
            "step_back_context": step_back_context
        })
        
        return answer

