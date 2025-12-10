"""
RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval

Part 13: RAPTOR implements recursive clustering and summarization to create
a hierarchical tree structure for retrieval.

Paper: https://arxiv.org/abs/2401.18059
"""

from typing import List, Dict, Optional
import numpy as np
from sklearn.cluster import KMeans
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class RAPTORIndexer:
    """
    RAPTOR Indexer for hierarchical document indexing.
    
    Creates a tree structure through recursive clustering and summarization:
    1. Cluster documents at each level
    2. Summarize each cluster
    3. Recursively repeat on summaries
    4. Build multi-level retrieval tree
    """
    
    def __init__(
        self,
        settings: Settings,
        embedding_model: Embeddings,
        llm: BaseChatModel,
        max_clusters: int = 5,
        max_levels: int = 3,
    ):
        """
        Initialize RAPTOR indexer.
        
        Args:
            settings: Configuration settings
            embedding_model: Embedding model for clustering
            llm: Language model for summarization
            max_clusters: Maximum number of clusters per level
            max_levels: Maximum depth of the tree
        """
        self.settings = settings
        self.embedding_model = embedding_model
        self.llm = llm
        self.max_clusters = max_clusters
        self.max_levels = max_levels
        
        # Store the hierarchical structure
        self.tree: Dict[int, List[Document]] = {}
        
        logger.info(f"Initialized RAPTOR with max_clusters={max_clusters}, max_levels={max_levels}")
    
    def _cluster_documents(
        self,
        documents: List[Document],
        n_clusters: Optional[int] = None
    ) -> Dict[int, List[Document]]:
        """
        Cluster documents using K-Means on embeddings.
        
        Args:
            documents: Documents to cluster
            n_clusters: Number of clusters (auto if None)
            
        Returns:
            Dictionary mapping cluster ID to documents
        """
        if len(documents) < 2:
            return {0: documents}
        
        # Determine number of clusters
        if n_clusters is None:
            n_clusters = min(self.max_clusters, len(documents) // 2)
        n_clusters = max(1, n_clusters)
        
        # Get embeddings
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_model.embed_documents(texts)
        embeddings_array = np.array(embeddings)
        
        # Cluster
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings_array)
        
        # Group by cluster
        clusters: Dict[int, List[Document]] = {}
        for idx, label in enumerate(labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(documents[idx])
        
        logger.debug(f"Clustered {len(documents)} docs into {len(clusters)} clusters")
        return clusters
    
    def _summarize_cluster(
        self,
        documents: List[Document],
        level: int
    ) -> Document:
        """
        Generate summary for a cluster of documents.
        
        Args:
            documents: Documents in the cluster
            level: Current level in the tree
            
        Returns:
            Summary document
        """
        # Combine document contents
        combined_text = "\n\n".join([
            f"Document {i+1}:\n{doc.page_content}"
            for i, doc in enumerate(documents)
        ])
        
        # Create summarization prompt
        prompt = f"""You are summarizing a cluster of related documents at level {level} in a hierarchical structure.

Please create a comprehensive summary that captures the main themes and key information from these documents:

{combined_text}

Summary:"""
        
        # Generate summary
        try:
            from langchain_core.messages import HumanMessage
            response = self.llm.invoke([HumanMessage(content=prompt)])
            summary_text = response.content
        except Exception as e:
            logger.warning(f"Summarization failed: {e}, using concatenation")
            # Fallback: just concatenate
            summary_text = " ".join([doc.page_content[:200] for doc in documents])
        
        # Create summary document with metadata
        summary_doc = Document(
            page_content=summary_text,
            metadata={
                "type": "raptor_summary",
                "level": level,
                "num_children": len(documents),
                "child_ids": [doc.metadata.get("doc_id", i) for i, doc in enumerate(documents)]
            }
        )
        
        logger.debug(f"Created summary at level {level} from {len(documents)} docs")
        return summary_doc
    
    def build_tree(
        self,
        documents: List[Document]
    ) -> Dict[int, List[Document]]:
        """
        Build hierarchical RAPTOR tree.
        
        Process:
        1. Level 0: Original documents
        2. Cluster documents, summarize each cluster
        3. Level 1: Cluster summaries
        4. Repeat recursively up to max_levels
        
        Args:
            documents: Base documents to index
            
        Returns:
            Tree structure (level -> documents)
        """
        logger.info(f"Building RAPTOR tree with {len(documents)} base documents")
        
        # Add doc IDs to metadata
        for i, doc in enumerate(documents):
            if "doc_id" not in doc.metadata:
                doc.metadata["doc_id"] = f"doc_{i}"
            doc.metadata["level"] = 0
        
        # Initialize tree with level 0 (original documents)
        self.tree[0] = documents
        current_level_docs = documents
        
        # Build higher levels
        for level in range(1, self.max_levels + 1):
            if len(current_level_docs) < 2:
                logger.info(f"Stopped at level {level-1}: too few documents to cluster")
                break
            
            # Cluster current level
            clusters = self._cluster_documents(current_level_docs)
            
            # Summarize each cluster
            summaries = []
            for cluster_id, cluster_docs in clusters.items():
                summary = self._summarize_cluster(cluster_docs, level)
                summary.metadata["cluster_id"] = cluster_id
                summary.metadata["doc_id"] = f"summary_L{level}_C{cluster_id}"
                summaries.append(summary)
            
            # Store this level
            self.tree[level] = summaries
            current_level_docs = summaries
            
            logger.info(f"Level {level}: {len(summaries)} summaries from {len(clusters)} clusters")
        
        logger.info(f"RAPTOR tree built with {len(self.tree)} levels")
        return self.tree
    
    def get_all_documents(self) -> List[Document]:
        """
        Get all documents from all levels.
        
        Returns:
            All documents in the tree
        """
        all_docs = []
        for level_docs in self.tree.values():
            all_docs.extend(level_docs)
        return all_docs
    
    def get_level_documents(self, level: int) -> List[Document]:
        """
        Get documents from a specific level.
        
        Args:
            level: Tree level
            
        Returns:
            Documents at that level
        """
        return self.tree.get(level, [])
    
    def retrieve_hierarchical(
        self,
        query_embedding: List[float],
        k: int = 3,
        level: Optional[int] = None
    ) -> List[Document]:
        """
        Retrieve documents hierarchically.
        
        If level is specified, retrieves from that level only.
        Otherwise, retrieves from all levels.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of documents to retrieve
            level: Specific level to retrieve from (None for all)
            
        Returns:
            Retrieved documents
        """
        if level is not None:
            # Retrieve from specific level
            docs = self.get_level_documents(level)
        else:
            # Retrieve from all levels
            docs = self.get_all_documents()
        
        if not docs:
            return []
        
        # Get embeddings for all documents
        texts = [doc.page_content for doc in docs]
        doc_embeddings = self.embedding_model.embed_documents(texts)
        
        # Calculate similarities
        query_array = np.array(query_embedding)
        similarities = []
        for doc_emb in doc_embeddings:
            doc_array = np.array(doc_emb)
            sim = np.dot(query_array, doc_array) / (
                np.linalg.norm(query_array) * np.linalg.norm(doc_array)
            )
            similarities.append(sim)
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:k]
        retrieved = [docs[i] for i in top_indices]
        
        logger.debug(f"Retrieved {len(retrieved)} docs hierarchically")
        return retrieved
    
    def retrieve_tree_traversal(
        self,
        query_embedding: List[float],
        top_k_per_level: int = 2
    ) -> List[Document]:
        """
        Retrieve by traversing from top to bottom.
        
        Start at highest level, retrieve top matches,
        then follow child links to lower levels.
        
        Args:
            query_embedding: Query embedding
            top_k_per_level: Number to retrieve at each level
            
        Returns:
            Retrieved leaf documents
        """
        if not self.tree:
            return []
        
        # Start from top level
        max_level = max(self.tree.keys())
        current_docs = self.tree[max_level]
        
        # Traverse down
        for level in range(max_level, 0, -1):
            # Retrieve top-k at this level
            retrieved = self.retrieve_hierarchical(
                query_embedding,
                k=top_k_per_level,
                level=level
            )
            
            if not retrieved:
                break
            
            # Get children of retrieved docs
            current_docs = []
            for doc in retrieved:
                child_ids = doc.metadata.get("child_ids", [])
                # Find children in lower level
                lower_level = level - 1
                if lower_level in self.tree:
                    for child_doc in self.tree[lower_level]:
                        if child_doc.metadata.get("doc_id") in child_ids:
                            current_docs.append(child_doc)
            
            if level == 1:
                # Reached base level
                return current_docs[:top_k_per_level * 2]
        
        return self.tree.get(0, [])[:top_k_per_level * 2]

