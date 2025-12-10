"""Advanced RAG chain with query transformation and reranking."""

from typing import List, Optional
from langchain_core.documents import Document
from enterprise_rag.config.settings import Settings
from enterprise_rag.chains.basic_rag import BasicRAGChain
from enterprise_rag.query_transform.multi_query import MultiQueryTransformer
from enterprise_rag.query_transform.rag_fusion import RAGFusionTransformer
from enterprise_rag.query_transform.decomposition import DecompositionTransformer
from enterprise_rag.query_transform.step_back import StepBackTransformer
from enterprise_rag.query_transform.hyde import HyDETransformer
from enterprise_rag.retrieval.reranker import Reranker
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class AdvancedRAGChain(BasicRAGChain):
    """
    Advanced RAG chain with query transformation and reranking.
    
    This chain extends BasicRAGChain with advanced techniques:
    - Multi-query transformation
    - RAG-Fusion with reciprocal rank fusion
    - Query decomposition
    - Step-back prompting
    - HyDE (Hypothetical Document Embeddings)
    - Document reranking
    
    Data flow:
    Query -> Query Transformer(s) -> Multi-Retrieval -> Reranker -> Generator -> Answer
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        use_multi_query: bool = False,
        use_rag_fusion: bool = False,
        use_decomposition: bool = False,
        use_step_back: bool = False,
        use_hyde: bool = False,
        use_reranking: bool = False,
    ):
        """
        Initialize the advanced RAG chain.
        
        Args:
            settings: Application settings
            use_multi_query: Enable multi-query transformation
            use_rag_fusion: Enable RAG-Fusion
            use_decomposition: Enable query decomposition
            use_step_back: Enable step-back prompting
            use_hyde: Enable HyDE
            use_reranking: Enable document reranking
        """
        super().__init__(settings)
        
        logger.info("Initializing AdvancedRAGChain")
        
        # Configuration
        self.use_multi_query = use_multi_query
        self.use_rag_fusion = use_rag_fusion
        self.use_decomposition = use_decomposition
        self.use_step_back = use_step_back
        self.use_hyde = use_hyde
        self.use_reranking = use_reranking
        
        # Initialize query transformers
        if use_multi_query:
            self.multi_query = MultiQueryTransformer(self.llm)
            logger.info("Enabled: Multi-Query")
        
        if use_rag_fusion:
            self.rag_fusion = RAGFusionTransformer(self.llm)
            logger.info("Enabled: RAG-Fusion")
        
        if use_decomposition:
            self.decomposition = DecompositionTransformer(self.llm)
            logger.info("Enabled: Decomposition")
        
        if use_step_back:
            self.step_back = StepBackTransformer(self.llm)
            logger.info("Enabled: Step-Back")
        
        if use_hyde:
            self.hyde = HyDETransformer(self.llm)
            logger.info("Enabled: HyDE")
        
        # Initialize reranker
        if use_reranking:
            self.reranker = Reranker()
            logger.info("Enabled: Reranking")
        
        logger.info("AdvancedRAGChain initialized successfully")
    
    def query(self, question: str, k: Optional[int] = None) -> str:
        """
        Execute advanced RAG workflow with enabled transformations.
        
        Args:
            question: User question
            k: Number of documents to retrieve
            
        Returns:
            Generated answer
        """
        logger.info(f"Processing advanced query: {question}")
        
        # Apply transformations and retrieve
        if self.use_hyde:
            # Use HyDE for retrieval
            logger.info("Using HyDE retrieval")
            documents = self.hyde.retrieve_with_hyde(
                question,
                self.retriever,
                k=k or self.settings.top_k
            )
        
        elif self.use_step_back:
            # Use step-back prompting
            logger.info("Using step-back prompting")
            normal_docs, step_back_docs = self.step_back.retrieve_with_step_back(
                question,
                self.retriever,
                k=k or self.settings.top_k
            )
            # Generate with both contexts
            return self.step_back.generate_answer_with_step_back(
                question,
                normal_docs,
                step_back_docs
            )
        
        elif self.use_decomposition:
            # Use query decomposition (recursive)
            logger.info("Using query decomposition")
            answer, _ = self.decomposition.answer_recursively(
                question,
                self.retriever
            )
            return answer
        
        elif self.use_rag_fusion or self.use_multi_query:
            # Use multi-query retrieval with reranking
            documents = self._multi_query_retrieve(question, k)
        
        else:
            # Standard retrieval
            documents = self.retrieve(question, k=k)
        
        # Generate answer
        answer = self.generate(question, documents)
        return answer
    
    def _multi_query_retrieve(
        self,
        question: str,
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Retrieve documents using multi-query approach.
        
        Args:
            question: Original question
            k: Number of documents to retrieve
            
        Returns:
            Retrieved and optionally reranked documents
        """
        # Generate multiple queries
        if self.use_rag_fusion:
            logger.info("Generating RAG-Fusion queries")
            queries = self.rag_fusion.transform(question)
        elif self.use_multi_query:
            logger.info("Generating multi-query perspectives")
            queries = self.multi_query.transform(question)
        else:
            queries = [question]
        
        logger.info(f"Retrieved queries: {len(queries)}")
        
        # Retrieve for each query
        all_results = self.retriever.retrieve_multiple_queries(
            queries,
            k=k or self.settings.top_k
        )
        
        # Apply reranking if enabled
        if self.use_reranking:
            logger.info("Applying reciprocal rank fusion")
            reranked = self.reranker.reciprocal_rank_fusion(all_results)
            documents = self.reranker.get_documents(
                reranked,
                top_k=k or self.settings.top_k
            )
        else:
            # Get unique documents
            documents = self.reranker.get_unique_documents(all_results) if hasattr(self, 'reranker') else all_results[0]
            if isinstance(documents, list) and all(isinstance(d, list) for d in documents):
                # Flatten if nested
                documents = [doc for sublist in documents for doc in sublist]
        
        return documents
    
    def query_with_sources(
        self,
        question: str,
        k: Optional[int] = None
    ) -> tuple[str, List[Document]]:
        """
        Execute advanced RAG workflow and return answer with sources.
        
        Args:
            question: User question
            k: Number of documents to retrieve
            
        Returns:
            Tuple of (answer, source_documents)
        """
        logger.info(f"Processing advanced query with sources: {question}")
        
        # For simplicity, retrieve documents based on configuration
        if self.use_hyde:
            documents = self.hyde.retrieve_with_hyde(
                question,
                self.retriever,
                k=k or self.settings.top_k
            )
        elif self.use_rag_fusion or self.use_multi_query:
            documents = self._multi_query_retrieve(question, k)
        else:
            documents = self.retrieve(question, k=k)
        
        # Generate
        answer = self.generate(question, documents)
        
        return answer, documents

