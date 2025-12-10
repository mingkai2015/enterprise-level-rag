"""Helper utility functions."""

from typing import List
import numpy as np
from langchain_core.documents import Document


def format_docs(docs: List[Document]) -> str:
    """
    Format a list of documents into a single string.
    
    Args:
        docs: List of documents to format
        
    Returns:
        Formatted string with all document contents
    """
    return "\n\n".join(doc.page_content for doc in docs)


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
        
    Returns:
        Cosine similarity score (0 to 1)
    """
    vec1_array = np.array(vec1)
    vec2_array = np.array(vec2)
    
    dot_product = np.dot(vec1_array, vec2_array)
    norm_vec1 = np.linalg.norm(vec1_array)
    norm_vec2 = np.linalg.norm(vec2_array)
    
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
    
    return float(dot_product / (norm_vec1 * norm_vec2))

