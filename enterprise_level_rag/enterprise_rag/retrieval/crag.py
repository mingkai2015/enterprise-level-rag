"""
CRAG: Corrective Retrieval Augmented Generation

Part 16: CRAG adds self-correction to RAG by evaluating retrieved documents
and taking corrective actions (web search, knowledge refinement).

Paper: https://arxiv.org/abs/2401.15884
"""

from typing import List, Dict, Literal, Optional
from enum import Enum
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class RelevanceDecision(str, Enum):
    """Document relevance assessment."""
    CORRECT = "correct"      # Documents are relevant
    AMBIGUOUS = "ambiguous"  # Uncertain relevance
    INCORRECT = "incorrect"  # Documents are not relevant


class DocumentGrade(BaseModel):
    """Grade for document relevance."""
    binary_score: str = Field(description="Relevance score: 'yes' or 'no'")


class CRAGRetriever:
    """
    CRAG: Corrective RAG with self-assessment.
    
    Process:
    1. Retrieve documents
    2. Assess relevance using LLM
    3. Take corrective action:
       - CORRECT: Use documents as-is
       - AMBIGUOUS: Refine knowledge strips
       - INCORRECT: Trigger web search or fallback
    """
    
    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel,
        base_retriever,
        enable_web_search: bool = False,
        confidence_threshold: float = 0.5,
    ):
        """
        Initialize CRAG retriever.
        
        Args:
            settings: Configuration settings
            llm: Language model for relevance assessment
            base_retriever: Base retriever for initial retrieval
            enable_web_search: Enable web search fallback
            confidence_threshold: Threshold for relevance decision
        """
        self.settings = settings
        self.llm = llm
        self.base_retriever = base_retriever
        self.enable_web_search = enable_web_search
        self.confidence_threshold = confidence_threshold
        
        logger.info(f"Initialized CRAG with web_search={enable_web_search}")
    
    def _assess_relevance(
        self,
        question: str,
        documents: List[Document]
    ) -> List[bool]:
        """
        Assess relevance of each document to the question.
        
        Args:
            question: User question
            documents: Retrieved documents
            
        Returns:
            List of relevance scores (True/False)
        """
        relevance_scores = []
        
        for doc in documents:
            prompt = f"""You are a grader assessing relevance of a retrieved document to a user question.

Retrieved document:
{doc.page_content}

User question: {question}

If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.

Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question."""
            
            try:
                # Structured output for reliability
                structured_llm = self.llm.with_structured_output(DocumentGrade)
                grade = structured_llm.invoke([HumanMessage(content=prompt)])
                
                is_relevant = grade.binary_score.lower() == "yes"
                relevance_scores.append(is_relevant)
                
                logger.debug(f"Doc relevance: {is_relevant}")
                
            except Exception as e:
                logger.warning(f"Relevance assessment failed: {e}, assuming relevant")
                relevance_scores.append(True)
        
        return relevance_scores
    
    def _make_decision(
        self,
        relevance_scores: List[bool]
    ) -> RelevanceDecision:
        """
        Make retrieval decision based on relevance scores.
        
        Args:
            relevance_scores: Relevance scores for each document
            
        Returns:
            Decision: CORRECT, AMBIGUOUS, or INCORRECT
        """
        if not relevance_scores:
            return RelevanceDecision.INCORRECT
        
        # Calculate relevance ratio
        num_relevant = sum(relevance_scores)
        total_docs = len(relevance_scores)
        relevance_ratio = num_relevant / total_docs
        
        logger.info(f"Relevance ratio: {relevance_ratio:.2f} ({num_relevant}/{total_docs})")
        
        # Decision logic
        if relevance_ratio >= 0.7:
            # Most documents are relevant
            return RelevanceDecision.CORRECT
        elif relevance_ratio >= 0.3:
            # Some documents are relevant
            return RelevanceDecision.AMBIGUOUS
        else:
            # Few or no relevant documents
            return RelevanceDecision.INCORRECT
    
    def _refine_knowledge(
        self,
        documents: List[Document],
        relevance_scores: List[bool]
    ) -> List[Document]:
        """
        Refine knowledge by extracting relevant strips.
        
        For AMBIGUOUS case: filter and extract only relevant parts.
        
        Args:
            documents: Retrieved documents
            relevance_scores: Relevance scores
            
        Returns:
            Refined documents
        """
        refined_docs = []
        
        for doc, is_relevant in zip(documents, relevance_scores):
            if is_relevant:
                # Keep relevant documents
                refined_docs.append(doc)
            else:
                # For irrelevant docs, try to extract any useful info
                # In a full implementation, would use knowledge decomposition
                # Here, we skip irrelevant docs
                logger.debug(f"Filtering out irrelevant doc")
        
        logger.info(f"Refined {len(documents)} docs to {len(refined_docs)} docs")
        return refined_docs
    
    def _web_search(
        self,
        question: str,
        num_results: int = 3
    ) -> List[Document]:
        """
        Perform web search as fallback.
        
        Args:
            question: Search query
            num_results: Number of results
            
        Returns:
            Web search results as documents
        """
        logger.info(f"Performing web search for: {question}")
        
        if not self.enable_web_search:
            logger.warning("Web search disabled, returning empty results")
            return []
        
        try:
            # In real implementation, use DuckDuckGo, Tavily, or other search APIs
            # from langchain_community.tools import DuckDuckGoSearchRun
            # search = DuckDuckGoSearchRun()
            # results = search.run(question)
            
            # Placeholder for demonstration
            logger.warning("Web search not implemented, using placeholder")
            return [
                Document(
                    page_content=f"Web search result for: {question}",
                    metadata={"source": "web_search", "type": "fallback"}
                )
            ]
            
        except Exception as e:
            logger.error(f"Web search failed: {e}")
            return []
    
    def retrieve(
        self,
        question: str,
        k: int = 5
    ) -> Dict:
        """
        CRAG retrieval with correction.
        
        Args:
            question: User question
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with documents and metadata
        """
        logger.info(f"CRAG retrieval for: {question}")
        
        # Step 1: Initial retrieval
        initial_docs = self.base_retriever.retrieve(question, k=k)
        logger.info(f"Retrieved {len(initial_docs)} initial documents")
        
        if not initial_docs:
            # No documents retrieved, try web search
            if self.enable_web_search:
                web_docs = self._web_search(question)
                return {
                    "documents": web_docs,
                    "decision": RelevanceDecision.INCORRECT,
                    "corrective_action": "web_search",
                    "num_filtered": 0
                }
            else:
                return {
                    "documents": [],
                    "decision": RelevanceDecision.INCORRECT,
                    "corrective_action": "none",
                    "num_filtered": 0
                }
        
        # Step 2: Assess relevance
        relevance_scores = self._assess_relevance(question, initial_docs)
        
        # Step 3: Make decision
        decision = self._make_decision(relevance_scores)
        
        # Step 4: Take corrective action
        if decision == RelevanceDecision.CORRECT:
            # Documents are good, use as-is
            logger.info("CORRECT: Using retrieved documents")
            return {
                "documents": initial_docs,
                "decision": decision,
                "corrective_action": "none",
                "num_filtered": 0
            }
        
        elif decision == RelevanceDecision.AMBIGUOUS:
            # Refine knowledge
            logger.info("AMBIGUOUS: Refining knowledge")
            refined_docs = self._refine_knowledge(initial_docs, relevance_scores)
            
            return {
                "documents": refined_docs,
                "decision": decision,
                "corrective_action": "knowledge_refinement",
                "num_filtered": len(initial_docs) - len(refined_docs)
            }
        
        else:  # INCORRECT
            # Trigger web search or use best available
            logger.info("INCORRECT: Triggering fallback")
            
            if self.enable_web_search:
                web_docs = self._web_search(question)
                # Combine with any relevant retrieved docs
                refined_docs = self._refine_knowledge(initial_docs, relevance_scores)
                all_docs = web_docs + refined_docs
                
                return {
                    "documents": all_docs,
                    "decision": decision,
                    "corrective_action": "web_search",
                    "num_filtered": len(initial_docs) - len(refined_docs)
                }
            else:
                # Use best available from initial retrieval
                refined_docs = self._refine_knowledge(initial_docs, relevance_scores)
                return {
                    "documents": refined_docs if refined_docs else initial_docs[:1],
                    "decision": decision,
                    "corrective_action": "best_effort",
                    "num_filtered": len(initial_docs) - len(refined_docs)
                }
    
    def retrieve_documents(self, question: str, k: int = 5) -> List[Document]:
        """
        Retrieve documents (simplified interface).
        
        Args:
            question: Question
            k: Number of documents
            
        Returns:
            Retrieved documents
        """
        result = self.retrieve(question, k)
        return result["documents"]

