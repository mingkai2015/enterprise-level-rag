"""Generation module for RAG responses."""

from .base_generator import BaseGenerator
from .prompts import PromptManager

__all__ = [
    "BaseGenerator",
    "PromptManager",
]

