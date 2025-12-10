"""Query decomposition (Part 7)."""

from typing import List, Tuple
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from enterprise_rag.core.llm import LanguageModel
from enterprise_rag.generation.prompts import PromptManager
from enterprise_rag.retrieval.base_retriever import BaseRetriever
from enterprise_rag.config.constants import DECOMPOSITION_QUERY_COUNT
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class DecompositionTransformer:
    """
    Query decomposition transformer for breaking down complex questions.
    
    This transformer decomposes complex questions into simpler sub-questions
    that can be answered independently or recursively.
    
    Based on RAG from Scratch Part 7.
    """
    
    def __init__(
        self,
        llm: LanguageModel,
        count: int = DECOMPOSITION_QUERY_COUNT
    ):
        """
        Initialize the decomposition transformer.
        
        Args:
            llm: Language model instance
            count: Number of sub-questions to generate
        """
        self.llm = llm
        self.count = count
        self.prompt = PromptManager.get_decomposition_prompt(count)
        
        # Create generation chain
        self.chain = (
            self.prompt
            | self.llm.llm
            | StrOutputParser()
            | (lambda x: x.split("\n"))
        )
        
        logger.info(f"Initialized DecompositionTransformer (count={count})")
    
    def decompose(self, question: str) -> List[str]:
        """
        Decompose a question into sub-questions.
        
        Args:
            question: Original complex question
            
        Returns:
            List of sub-questions
        """
        logger.info("Decomposing question into sub-questions")
        
        sub_questions = self.chain.invoke({"question": question})
        
        # Filter empty strings and clean up
        sub_questions = [q.strip() for q in sub_questions if q.strip()]
        
        logger.info(f"Decomposed into {len(sub_questions)} sub-questions")
        return sub_questions
    
    def format_qa_pair(self, question: str, answer: str) -> str:
        """
        Format a question-answer pair.
        
        Args:
            question: Question text
            answer: Answer text
            
        Returns:
            Formatted Q&A string
        """
        return f"Question: {question}\nAnswer: {answer}\n"
    
    def answer_recursively(
        self,
        question: str,
        retriever: BaseRetriever,
        sub_questions: List[str] = None
    ) -> Tuple[str, str]:
        """
        Answer question recursively using sub-questions.
        
        Args:
            question: Original question
            retriever: Document retriever
            sub_questions: Optional pre-generated sub-questions
            
        Returns:
            Tuple of (final_answer, accumulated_qa_pairs)
        """
        if sub_questions is None:
            sub_questions = self.decompose(question)
        
        logger.info(f"Answering {len(sub_questions)} sub-questions recursively")
        
        # Get recursive prompt
        recursive_prompt = PromptManager.get_recursive_rag_prompt()
        
        # Initialize Q&A pairs accumulator
        q_a_pairs = ""
        
        # Answer each sub-question
        for i, sub_q in enumerate(sub_questions, 1):
            logger.info(f"Answering sub-question {i}/{len(sub_questions)}")
            
            # Retrieve context for this sub-question
            docs = retriever.retrieve(sub_q)
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Create RAG chain for this sub-question
            chain = recursive_prompt | self.llm.llm | StrOutputParser()
            
            # Generate answer
            answer = chain.invoke({
                "question": sub_q,
                "context": context,
                "q_a_pairs": q_a_pairs
            })
            
            # Update Q&A pairs
            qa_pair = self.format_qa_pair(sub_q, answer)
            q_a_pairs = q_a_pairs + "\n---\n" + qa_pair if q_a_pairs else qa_pair
        
        # Return the last answer and all Q&A pairs
        return answer, q_a_pairs

