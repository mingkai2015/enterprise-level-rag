"""Language model wrapper."""

from typing import Optional, List, Any
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from enterprise_rag.config.settings import Settings
from enterprise_rag.utils.logger import get_logger

logger = get_logger(__name__)


class LanguageModel:
    """
    Wrapper for language models.
    
    This class provides a unified interface for different LLMs
    and handles configuration, retries, and error handling.
    Supports both OpenAI and Ollama providers.
    """
    
    def __init__(
        self,
        settings: Settings,
        temperature: Optional[float] = None,
        max_retries: int = 3
    ):
        """
        Initialize the language model.
        
        Args:
            settings: Application settings
            temperature: Model temperature (overrides settings if provided)
            max_retries: Maximum number of retries on failure
        """
        self.settings = settings
        self.provider = settings.model_provider
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_retries = max_retries
        
        if self.provider == "ollama":
            # Use Ollama
            from langchain_community.llms import Ollama
            from langchain_community.chat_models import ChatOllama
            
            self.model_name = settings.ollama_model
            logger.info(
                f"Initializing Ollama LLM: {self.model_name} "
                f"(temperature={self.temperature})"
            )
            
            self._llm = ChatOllama(
                model=self.model_name,
                base_url=settings.ollama_base_url,
                temperature=self.temperature
            )
        else:
            # Use OpenAI
            self.model_name = settings.llm_model
            logger.info(
                f"Initializing OpenAI LLM: {self.model_name} "
                f"(temperature={self.temperature})"
            )
            
            self._llm = ChatOpenAI(
                model=self.model_name,
                temperature=self.temperature,
                openai_api_key=settings.openai_api_key,
                max_retries=max_retries
            )
    
    def invoke(self, messages: List[BaseMessage]) -> str:
        """
        Invoke the model with a list of messages.
        
        Args:
            messages: List of chat messages
            
        Returns:
            Model response text
        """
        try:
            response = self._llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"Error invoking LLM: {e}")
            raise
    
    def invoke_with_prompt(self, prompt: str, system_message: Optional[str] = None) -> str:
        """
        Invoke the model with a simple text prompt.
        
        Args:
            prompt: User prompt text
            system_message: Optional system message
            
        Returns:
            Model response text
        """
        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))
        messages.append(HumanMessage(content=prompt))
        
        return self.invoke(messages)
    
    def with_structured_output(self, schema: Any) -> BaseChatModel:
        """
        Get an LLM configured for structured output.
        
        Args:
            schema: Pydantic model or JSON schema for output
            
        Returns:
            LLM configured with structured output
        """
        return self._llm.with_structured_output(schema)
    
    @property
    def llm(self) -> BaseChatModel:
        """Get the underlying LLM object."""
        return self._llm

