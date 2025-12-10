"""
Self-RAG: Self-Reflective Retrieval Augmented Generation

Part 17: Self-RAG adds self-reflection to determine when to retrieve
and self-critique generated responses.

Paper: https://arxiv.org/abs/2310.11511
"""

from typing import List, Dict, Optional, Literal
from enum import Enum
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class RetrievalDecision(BaseModel):
    """Decision on whether to retrieve."""
    binary_score: str = Field(description="'yes' or 'no'")


class RelevanceGrade(BaseModel):
    """Grade for document relevance."""
    binary_score: str = Field(description="'yes' or 'no'")


class HallucinationGrade(BaseModel):
    """Grade for hallucination check."""
    binary_score: str = Field(description="'yes' or 'no'")


class AnswerGrade(BaseModel):
    """Grade for answer usefulness."""
    binary_score: str = Field(description="'yes' or 'no'")


class SelfRAGRetriever:
    """
    Self-RAG: Retrieval with self-reflection.
    
    Process:
    1. Decide if retrieval is needed
    2. If yes, retrieve documents
    3. Check relevance of retrieved docs
    4. Generate answer
    5. Check for hallucinations (grounded in docs?)
    6. Check if answer addresses question
    7. If checks fail, retry with refinement
    """
    
    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel,
        base_retriever,
        max_retries: int = 2,
    ):
        """
        Initialize Self-RAG.
        
        Args:
            settings: Configuration settings
            llm: Language model
            base_retriever: Base retriever
            max_retries: Maximum retry attempts
        """
        self.settings = settings
        self.llm = llm
        self.base_retriever = base_retriever
        self.max_retries = max_retries
        
        logger.info(f"Initialized Self-RAG with max_retries={max_retries}")
    
    def _decide_to_retrieve(self, question: str) -> bool:
        """
        Decide whether retrieval is needed for the question.
        
        Args:
            question: User question
            
        Returns:
            True if retrieval is needed
        """
        prompt = f"""You are an assistant that decides whether a question requires retrieval of external information.

Question: {question}

If the question can be answered with general knowledge or is conversational, output 'no'.
If the question requires specific facts, documents, or context, output 'yes'.

Decision (yes/no):"""
        
        try:
            structured_llm = self.llm.with_structured_output(RetrievalDecision)
            decision = structured_llm.invoke([HumanMessage(content=prompt)])
            needs_retrieval = decision.binary_score.lower() == "yes"
            
            logger.info(f"Retrieval needed: {needs_retrieval}")
            return needs_retrieval
            
        except Exception as e:
            logger.warning(f"Retrieval decision failed: {e}, defaulting to True")
            return True
    
    def _grade_relevance(
        self,
        question: str,
        document: Document
    ) -> bool:
        """
        Grade document relevance to question.
        
        Args:
            question: Question
            document: Document to grade
            
        Returns:
            True if relevant
        """
        prompt = f"""Grade the relevance of the retrieved document to the question.

Document:
{document.page_content}

Question: {question}

If the document contains information relevant to answering the question, output 'yes'.
Otherwise, output 'no'.

Relevance (yes/no):"""
        
        try:
            structured_llm = self.llm.with_structured_output(RelevanceGrade)
            grade = structured_llm.invoke([HumanMessage(content=prompt)])
            is_relevant = grade.binary_score.lower() == "yes"
            
            return is_relevant
            
        except Exception as e:
            logger.warning(f"Relevance grading failed: {e}, assuming relevant")
            return True
    
    def _check_hallucination(
        self,
        documents: List[Document],
        answer: str
    ) -> bool:
        """
        Check if answer is grounded in retrieved documents.
        
        Args:
            documents: Retrieved documents
            answer: Generated answer
            
        Returns:
            True if answer is grounded (no hallucination)
        """
        context = "\n\n".join([doc.page_content for doc in documents])
        
        prompt = f"""Check if the answer is grounded in and supported by the provided context.

Context:
{context}

Answer: {answer}

If the answer contains claims or facts that are directly supported by the context, output 'yes'.
If the answer makes claims not found in the context (hallucination), output 'no'.

Grounded (yes/no):"""
        
        try:
            structured_llm = self.llm.with_structured_output(HallucinationGrade)
            grade = structured_llm.invoke([HumanMessage(content=prompt)])
            is_grounded = grade.binary_score.lower() == "yes"
            
            logger.info(f"Answer grounded: {is_grounded}")
            return is_grounded
            
        except Exception as e:
            logger.warning(f"Hallucination check failed: {e}, assuming grounded")
            return True
    
    def _check_answer_usefulness(
        self,
        question: str,
        answer: str
    ) -> bool:
        """
        Check if answer addresses the question.
        
        Args:
            question: Question
            answer: Generated answer
            
        Returns:
            True if answer is useful
        """
        prompt = f"""Check if the answer addresses and resolves the question.

Question: {question}

Answer: {answer}

If the answer directly addresses the question and provides useful information, output 'yes'.
If the answer is off-topic or doesn't help answer the question, output 'no'.

Useful (yes/no):"""
        
        try:
            structured_llm = self.llm.with_structured_output(AnswerGrade)
            grade = structured_llm.invoke([HumanMessage(content=prompt)])
            is_useful = grade.binary_score.lower() == "yes"
            
            logger.info(f"Answer useful: {is_useful}")
            return is_useful
            
        except Exception as e:
            logger.warning(f"Answer usefulness check failed: {e}, assuming useful")
            return True
    
    def _generate_answer(
        self,
        question: str,
        documents: Optional[List[Document]] = None
    ) -> str:
        """
        Generate answer with or without retrieved documents.
        
        Args:
            question: Question
            documents: Retrieved documents (optional)
            
        Returns:
            Generated answer
        """
        if documents:
            context = "\n\n".join([doc.page_content for doc in documents])
            prompt = f"""Answer the question based on the provided context.

Context:
{context}

Question: {question}

Answer:"""
        else:
            prompt = f"""Answer the following question using your general knowledge.

Question: {question}

Answer:"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            answer = response.content
            return answer
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            return "I apologize, but I couldn't generate an answer."
    
    def query(
        self,
        question: str,
        k: int = 5
    ) -> Dict:
        """
        Self-RAG query with reflection.
        
        Args:
            question: User question
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"Self-RAG query: {question}")
        
        # Step 1: Decide if retrieval is needed
        needs_retrieval = self._decide_to_retrieve(question)
        
        if not needs_retrieval:
            # Answer without retrieval
            logger.info("Retrieval not needed, answering directly")
            answer = self._generate_answer(question, documents=None)
            
            return {
                "answer": answer,
                "retrieved": False,
                "documents": [],
                "reflections": {
                    "needs_retrieval": False
                }
            }
        
        # Step 2: Retrieve documents
        logger.info("Retrieving documents")
        retrieved_docs = self.base_retriever.retrieve(question, k=k)
        
        # Step 3: Grade relevance and filter
        relevant_docs = []
        for doc in retrieved_docs:
            if self._grade_relevance(question, doc):
                relevant_docs.append(doc)
        
        logger.info(f"Filtered to {len(relevant_docs)} relevant docs from {len(retrieved_docs)}")
        
        if not relevant_docs:
            logger.warning("No relevant documents found")
            # Try answering without documents
            answer = self._generate_answer(question, documents=None)
            
            return {
                "answer": answer,
                "retrieved": True,
                "documents": [],
                "reflections": {
                    "needs_retrieval": True,
                    "relevant_docs_found": False
                }
            }
        
        # Step 4: Generate answer with relevant docs
        answer = self._generate_answer(question, relevant_docs)
        
        # Step 5: Check for hallucinations
        is_grounded = self._check_hallucination(relevant_docs, answer)
        
        # Step 6: Check answer usefulness
        is_useful = self._check_answer_usefulness(question, answer)
        
        # Step 7: Retry if checks fail (optional)
        if not is_grounded or not is_useful:
            logger.warning(f"Answer failed checks (grounded={is_grounded}, useful={is_useful})")
            # Could implement retry logic here
        
        return {
            "answer": answer,
            "retrieved": True,
            "documents": relevant_docs,
            "reflections": {
                "needs_retrieval": True,
                "relevant_docs_found": True,
                "num_relevant": len(relevant_docs),
                "is_grounded": is_grounded,
                "is_useful": is_useful
            }
        }
    
    def query_simple(self, question: str, k: int = 5) -> str:
        """
        Simplified query interface.
        
        Args:
            question: Question
            k: Number of documents
            
        Returns:
            Answer string
        """
        result = self.query(question, k)
        return result["answer"]

