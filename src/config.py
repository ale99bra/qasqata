"""Configuration management with explicit LLM provider routing.

IMPORTANT: This module implements cost protection by NEVER silently falling back
to OpenAI API when Ollama is unavailable. Users must explicitly opt-in to OpenAI.
"""

import os
import httpx
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI
import ollama


# Load environment variables from .env file
load_dotenv()


class LLMConfig:
    """Configuration holder for LLM settings and health checks."""
    
    def __init__(self):
        self._ollama_client = None
        self._openai_client = None
        self._embedding_model = None
        self._embedding_transformer = None
        
    @property
    def provider(self) -> str:
        """Get configured LLM provider from environment."""
        return os.getenv("LLM_PROVIDER", "ollama").lower()
    
    @property
    def ollama_host(self) -> str:
        """Get Ollama host URL."""
        return os.getenv("OLLAMA_HOST", "http://localhost:11434")
    
    @property
    def embedding_model_name(self) -> str:
        """Get configured embedding model name."""
        return os.getenv(
            "EMBEDDING_MODEL", 
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    
    @property
    def openai_api_key(self) -> Optional[str]:
        """Get OpenAI API key (required when LLM_PROVIDER=openai)."""
        return os.getenv("OPENAI_API_KEY")
    
    @property
    def default_model_name(self) -> str:
        """Get default Ollama model name."""
        return os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.1")

# Singleton instance
_config = LLMConfig()


def get_llm(provider: Optional[str] = None, model_name: Optional[str] = None) -> Dict[str, Any]:
    """Get LLM client configuration based on explicit provider selection.
    
    Args:
        provider: 'ollama' (default) or 'openai'. Must be explicitly configured.
                   NOT inferred automatically - Ollama failure will raise error.
        model_name: Model name to use (e.g., 'llama3.1', 'mistral')
        
    Returns:
        Dict containing the appropriate client and configuration
        
    Raises:
        ConnectionError: If Ollama is unavailable and provider='ollama'
        ValueError: If OpenAI API key not provided when provider='openai'
    
    IMPORTANT: This function NEVER silently falls back from ollama to openai.
               If Ollama is down, it raises a clear error message.
    """
    # Determine actual provider (default to 'ollama' if not specified)
    actual_provider = (provider or _config.provider).lower()
    if model_name is None:
        model_name = (
            os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            if actual_provider == "openai"
            else _config.default_model_name
        )
    
    if actual_provider == "openai":
        # Explicit OpenAI opt-in
        api_key = _config.openai_api_key
        
        if not api_key:
            raise ValueError(
                "OpenAI API key not configured. Set OPENAI_API_KEY in your .env file\n"
                "before using LLM_PROVIDER=openai.\n\nTo use Ollama instead:\n"
                "  LLM_PROVIDER=ollama\n"
                "OLLAMA_HOST=http://localhost:11434"
            )
        
        return {
            "client": OpenAI(api_key=api_key),
            "model": model_name,
            "provider": "openai",
            "config": {
                "host": None,
                "default_model": None,
            }
        }

    elif actual_provider == "ollama":
        # Ollama is the default and ONLY local option
        try:
            ollama_client = ollama.Client(host=_config.ollama_host)
            models_response = ollama_client.list()
            models = getattr(models_response, "models", None)
            if models is None and isinstance(models_response, dict):
                models = models_response.get("models", [])
            available_models = [
                getattr(model, "model", None)
                or getattr(model, "name", None)
                or (model.get("name") if isinstance(model, dict) else None)
                for model in models or []
            ]
            available_models = [model for model in available_models if model]
            
            if not _is_model_available(available_models, model_name):
                available = available_models[0] if available_models else None
                suggested_model = (
                    f"OLLAMA_DEFAULT_MODEL={available}"
                    if available
                    else "OLLAMA_DEFAULT_MODEL=any-available-model"
                )
                raise ConnectionError(
                    f"Model '{model_name}' not found on Ollama.\n\n"
                    f"Available models: {available_models}\n\n"
                    f"To use a different model, add to .env:\n"
                    f"  {suggested_model}"
                )
            
            return {
                "client": ollama_client,
                "model": model_name if _is_model_available(available_models, model_name) else available_models[0],
                "provider": "ollama",
                "config": {
                    "host": _config.ollama_host,
                    "default_model": model_name,
                }
            }
            
        except ConnectionError:
            raise

        except (ollama.RequestError, ollama.ResponseError, httpx.HTTPError, OSError) as e:
            raise ConnectionError(
                f"Failed to connect to Ollama at {_config.ollama_host}\n\n"
                f"Ollama Error: {str(e)}\n\n"
                "Please ensure:\n"
                "  1. Ollama is installed and running (docker or native)\n"
                "  2. The default model (e.g., llama3.1) is pulled\n"
                "     Run: ollama pull llama3.1\n"
                "  3. A proper port mapping if behind proxy/firewall"
            ) from e
        
    
    else:
        raise ValueError(f"Unsupported LLM provider: {actual_provider}. Must be 'ollama' or 'openai'.")


def _is_model_available(available_models, model_name) -> bool:
    return any(model_name.lower() in model.lower() for model in available_models)


def get_embedding_model(model_name=None):
    from sentence_transformers import SentenceTransformer
    
    if model_name is None:
        model_name = _config.embedding_model_name
    
    try:
        model = SentenceTransformer(model_name, device="cpu")
        return model
    except Exception as e:
        raise RuntimeError(
            f"Failed to load embedding model '{model_name}': {str(e)}\n\n"
            "Troubleshooting:\n"
            "  1. Download the model: pip install sentence-transformers\n"
            "  2. Load with GPU support (if available): device='cuda'\n"
        ) from e


def clear_embedding_model():
    global _config
    if hasattr(_config, '_embedding_transformer'):
        delattr(_config, '_embedding_transformer')


def get_ollama_client():
    from ollama import Client
    return Client(host=_config.ollama_host)


def get_openai_client():
    return OpenAI(api_key=_config.openai_api_key)
