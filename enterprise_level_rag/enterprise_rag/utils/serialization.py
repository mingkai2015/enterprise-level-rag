"""Document serialization utilities."""

from typing import List
from langchain.load import dumps, loads
from langchain_core.documents import Document


def serialize_docs(documents: List[Document]) -> List[str]:
    """
    Serialize documents to JSON strings.
    
    Args:
        documents: List of documents to serialize
        
    Returns:
        List of serialized document strings
    """
    return [dumps(doc) for doc in documents]


def deserialize_docs(serialized_docs: List[str]) -> List[Document]:
    """
    Deserialize documents from JSON strings.
    
    Args:
        serialized_docs: List of serialized document strings
        
    Returns:
        List of Document objects
    """
    return [loads(doc) for doc in serialized_docs]

