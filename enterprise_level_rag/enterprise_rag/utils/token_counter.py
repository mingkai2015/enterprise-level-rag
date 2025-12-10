"""Token counting utilities."""

from typing import List
import tiktoken
from langchain_core.documents import Document


def num_tokens_from_string(string: str, encoding_name: str = "cl100k_base") -> int:
    """
    Count the number of tokens in a text string.
    
    Args:
        string: Text to count tokens for
        encoding_name: Name of the tiktoken encoding
        
    Returns:
        Number of tokens in the string
    """
    encoding = tiktoken.get_encoding(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens


def count_tokens(documents: List[Document], encoding_name: str = "cl100k_base") -> int:
    """
    Count total tokens across multiple documents.
    
    Args:
        documents: List of documents to count
        encoding_name: Name of the tiktoken encoding
        
    Returns:
        Total number of tokens
    """
    total_tokens = 0
    for doc in documents:
        total_tokens += num_tokens_from_string(doc.page_content, encoding_name)
    return total_tokens

