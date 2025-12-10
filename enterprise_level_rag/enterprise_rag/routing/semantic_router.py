"""Semantic routing using embeddings (Part 10)."""

from typing import List, Callable, Dict, Any
from langchain_core.prompts import PromptTemplate
from enterprise_rag.core.embeddings import EmbeddingModel
from enterprise_rag.utils.helpers import cosine_similarity
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class SemanticRouter:
    """
    Semantic router using embedding similarity.
    
    This router compares query embeddings with template embeddings
    to route queries to appropriate handlers based on semantic similarity.
    
    Based on RAG from Scratch Part 10.
    """
    
    def __init__(self, embedding_model: EmbeddingModel):
        """
        Initialize the semantic router.
        
        Args:
            embedding_model: Embedding model instance
        """
        self.embedding_model = embedding_model
        self.prompt_templates: List[str] = []
        self.template_embeddings: List[List[float]] = []
        self.route_names: List[str] = []
        self.routes: Dict[str, Callable] = {}
        
        logger.info("Initialized SemanticRouter")
    
    def add_route(
        self,
        name: str,
        template: str,
        handler: Callable
    ) -> None:
        """
        Add a route with its template and handler.
        
        Args:
            name: Route name
            template: Template text representing this route
            handler: Function to handle this route
        """
        logger.info(f"Adding route: {name}")
        
        # Embed template
        embedding = self.embedding_model.embed_query(template)
        
        # Store
        self.route_names.append(name)
        self.prompt_templates.append(template)
        self.template_embeddings.append(embedding)
        self.routes[name] = handler
        
        logger.info(f"Added route: {name}")
    
    def route(self, question: str) -> str:
        """
        Route a question to the most similar template.
        
        Args:
            question: User question
            
        Returns:
            Route name
        """
        if not self.template_embeddings:
            raise ValueError("No routes have been added")
        
        logger.info("Routing question using semantic similarity")
        
        # Embed question
        query_embedding = self.embedding_model.embed_query(question)
        
        # Compute similarities
        similarities = [
            cosine_similarity(query_embedding, template_emb)
            for template_emb in self.template_embeddings
        ]
        
        # Get most similar
        max_idx = similarities.index(max(similarities))
        route_name = self.route_names[max_idx]
        
        logger.info(
            f"Routed to: {route_name} "
            f"(similarity: {similarities[max_idx]:.3f})"
        )
        
        return route_name
    
    def route_and_execute(self, question: str, **kwargs) -> Any:
        """
        Route a question and execute the appropriate handler.
        
        Args:
            question: User question
            **kwargs: Additional arguments to pass to handler
            
        Returns:
            Result from the handler
        """
        route_name = self.route(question)
        handler = self.routes[route_name]
        
        logger.info(f"Executing handler for route: {route_name}")
        return handler(question, **kwargs)

