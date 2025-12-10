"""Indexing module for document processing."""

from .loaders import DocumentLoader
from .splitters import TextSplitterManager
from .base_indexer import BaseIndexer
from .multi_representation import MultiRepresentationIndexer

__all__ = [
    "DocumentLoader",
    "TextSplitterManager",
    "BaseIndexer",
    "MultiRepresentationIndexer",
]

