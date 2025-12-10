"""Prompt templates for RAG generation."""

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from typing import Dict


class PromptManager:
    """
    Manager for RAG prompt templates.
    
    This class provides various prompt templates used throughout
    the RAG system.
    """
    
    # Basic RAG prompt
    BASIC_RAG_TEMPLATE = """Answer the question based only on the following context:

{context}

Question: {question}
"""
    
    # Multi-query generation prompt
    MULTI_QUERY_TEMPLATE = """You are an AI language model assistant. Your task is to generate {count} 
different versions of the given user question to retrieve relevant documents from a vector 
database. By generating multiple perspectives on the user question, your goal is to help
the user overcome some of the limitations of the distance-based similarity search. 
Provide these alternative questions separated by newlines. Original question: {question}"""
    
    # RAG-Fusion query generation prompt
    RAG_FUSION_TEMPLATE = """You are a helpful assistant that generates multiple search queries based on a single input query.
Generate {count} search queries related to: {question}
Output ({count} queries):"""
    
    # Query decomposition prompt
    DECOMPOSITION_TEMPLATE = """You are a helpful assistant that generates multiple sub-questions related to an input question.
The goal is to break down the input into a set of sub-problems / sub-questions that can be answered in isolation.
Generate {count} search queries related to: {question}
Output ({count} queries):"""
    
    # Step-back prompting template
    STEP_BACK_SYSTEM = """You are an expert at world knowledge. Your task is to step back and paraphrase a question to a more generic step-back question, which is easier to answer."""
    
    STEP_BACK_TEMPLATE = """What is a more generic question that would help answer: {question}"""
    
    # HyDE prompt
    HYDE_TEMPLATE = """Please write a scientific paper passage to answer the question
Question: {question}
Passage:"""
    
    # Recursive RAG prompt with Q&A pairs
    RECURSIVE_RAG_TEMPLATE = """Here is the question you need to answer:

--- 
{question}
---

Here is any available background question + answer pairs:

---
{q_a_pairs}
---

Here is additional context relevant to the question: 

---
{context}
---

Use the above context and any background question + answer pairs to answer the question: {question}
"""
    
    # Response prompt for step-back
    STEP_BACK_RESPONSE_TEMPLATE = """You are an expert of world knowledge. I am going to ask you a question. Your response should be comprehensive and not contradicted with the following context if they are relevant. Otherwise, ignore them if they are not relevant.

{normal_context}
{step_back_context}

Original Question: {question}
Answer:"""
    
    @classmethod
    def get_basic_rag_prompt(cls) -> ChatPromptTemplate:
        """Get basic RAG prompt template."""
        return ChatPromptTemplate.from_template(cls.BASIC_RAG_TEMPLATE)
    
    @classmethod
    def get_multi_query_prompt(cls, count: int = 5) -> ChatPromptTemplate:
        """Get multi-query generation prompt."""
        template = cls.MULTI_QUERY_TEMPLATE.format(count=count, question="{question}")
        return ChatPromptTemplate.from_template(template)
    
    @classmethod
    def get_rag_fusion_prompt(cls, count: int = 4) -> ChatPromptTemplate:
        """Get RAG-fusion query generation prompt."""
        template = cls.RAG_FUSION_TEMPLATE.format(count=count, question="{question}")
        return ChatPromptTemplate.from_template(template)
    
    @classmethod
    def get_decomposition_prompt(cls, count: int = 3) -> ChatPromptTemplate:
        """Get query decomposition prompt."""
        template = cls.DECOMPOSITION_TEMPLATE.format(count=count, question="{question}")
        return ChatPromptTemplate.from_template(template)
    
    @classmethod
    def get_step_back_prompt(cls) -> ChatPromptTemplate:
        """Get step-back prompting template."""
        return ChatPromptTemplate.from_messages([
            ("system", cls.STEP_BACK_SYSTEM),
            ("human", cls.STEP_BACK_TEMPLATE),
        ])
    
    @classmethod
    def get_hyde_prompt(cls) -> ChatPromptTemplate:
        """Get HyDE prompt template."""
        return ChatPromptTemplate.from_template(cls.HYDE_TEMPLATE)
    
    @classmethod
    def get_recursive_rag_prompt(cls) -> ChatPromptTemplate:
        """Get recursive RAG prompt with Q&A pairs."""
        return ChatPromptTemplate.from_template(cls.RECURSIVE_RAG_TEMPLATE)
    
    @classmethod
    def get_step_back_response_prompt(cls) -> ChatPromptTemplate:
        """Get step-back response prompt."""
        return ChatPromptTemplate.from_template(cls.STEP_BACK_RESPONSE_TEMPLATE)

