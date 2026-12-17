"""Configuration management with explicit LLM provider routing.

IMPORTANT: This module implements cost protection by NEVER silently falling back
to OpenAI API when Ollama is unavailable. Users must explicitly opt-in to OpenAI.
"""

import os
import httpx
from pathlib import Path
from typing import Optional, Dict, Any
from urllib.parse import urlparse
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _resolve_cache_path(environment_name: str, default: str) -> None:
    """Resolve relative Hugging Face cache paths from the project root."""
    configured = os.getenv(environment_name)
    if not configured:
        # Try loading from .env file in PROJECT_ROOT
        env_path = PROJECT_ROOT / ".env"
        try:
            import dotenv
            dotenv.load_dotenv(dotenv_path=str(env_path))
        except Exception:
            pass  # Fall through to empty string
        configured = os.getenv(environment_name)
    if not configured:
        configured = default
    cache_path = Path(configured).expanduser()
    if not cache_path.is_absolute():
        cache_path = PROJECT_ROOT / cache_path
    os.environ[environment_name] = str(cache_path.resolve())


_resolve_cache_path("HF_HOME", "./.cache/huggingface")
_resolve_cache_path("HF_HUB_CACHE", "./.cache/huggingface/hub")

from openai import OpenAI  # noqa: E402
import ollama  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: E402

# Load environment variables from .env file


def _parse_cli_args():
    """Parse LLM provider from command-line arguments.

    CLI Flags Supported:
        --provider <value>:  Set provider explicitly (e.g., --provider ollama)
        --ollama:            Flag style, no value needed
        --openai:            Flag style, no value needed

    Returns:
        str: 'ollama' or 'openai' if provided via CLI flag, else None

    Examples:
        python -m uvicorn api.main:app --provider ollama
        python -m uvicorn api.main:app --ollama
    """
    # Import sys here to avoid circular dependency issues at module load
    import sys as _sys
    
    # Iterate through arguments, skipping the first one (script name)
    args = _sys.argv[1:]

    for i, arg in enumerate(args):
        if arg == "--provider":
            # Handle --provider followed by value (e.g., --provider ollama)
            # The next argument should be the provider value
            if i + 1 < len(args):
                return args[i + 1].lower()
            continue

        # Check for --ollama or --openai flags (accept without value)
        if arg in ("--ollama", "--openai"):
            return arg.lower()

    return None


def _validate_provider(provider: str, env_name: str) -> bool:
    """Validate that provider is a valid value.

    Args:
        provider: Provider string to validate (e.g., 'ollama', 'openai')
        env_name: Name of environment variable this would set (for error messages)

    Returns:
        bool: True if valid, raises ValueError if invalid

    Raises:
        ValueError: If provider is not 'ollama' or 'openai'
    """
    valid_providers = ("ollama", "openai")
    provider_lower = provider.lower().strip()

    if provider_lower not in valid_providers:
        raise ValueError(
            f"Invalid {env_name} value '{provider}'. "
            f"Must be one of: {', '.join(valid_providers)}."
        )

    return True
    
def parse_online_mode():
    """Parse --online or --offline flag from CLI arguments.
        
    Returns:
        bool: True if --online was specified, False otherwise
    """
    import sys as _sys
    for arg in _sys.argv[1:]:
        if arg == '--online':
            return True
        elif arg == '--offline':
            return False
    return False


def _apply_cli_provider():
    """Apply CLI-provided provider to environment variables.

    This function should be called early (before env vars are loaded from .env)
    to ensure CLI arguments take precedence over environment variable settings.

    The precedence order is:
        1. CLI argument (--provider, --ollama, or --openai) - takes highest priority
        2. Environment variable (LLM_PROVIDER) - from .env file
        3. Default value ("ollama") - used if none of the above are set

    This function parses sys.argv to check for CLI flags and sets LLM_PROVIDER
    in os.environ if a valid provider is found.
    """
    # Parse CLI args (re-parsing here as well for consistency)
    cli_provider = _parse_cli_args()

    if cli_provider:
        os.environ["LLM_PROVIDER"] = cli_provider.lower().strip()
    
    # Apply --online/--offline flag to OFFLINE env var
    cli_provided_offline_mode = parse_online_mode()
    if cli_provided_offline_mode:
        # If --online was specified, set OFFLINE=false
        os.environ["OFFLINE"] = "false"

class LLMConfig:
    """Configuration holder for LLM settings and health checks."""
    
    def __init__(self):
        self._ollama_client = None
        self._openai_client = None
        self._embedding_model = None
        self._embedding_transformer = None
        
        # Parse CLI args and apply to environment at module load time
        _apply_cli_provider()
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


def is_offline_mode() -> bool:
    """Return whether the process is restricted to local-only operations."""
    value = os.getenv("OFFLINE", "true").strip().lower()
    if value not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValueError(
            f"Invalid OFFLINE value '{value}'. Use true or false."
        )
    return value in {"true", "1", "yes"}


def get_embedding_model_name() -> str:
    """Return the configured embedding model name."""
    return _config.embedding_model_name


def get_embedding_model_identity(model_name=None) -> str:
    """Return a cache-safe model name and resolved Hugging Face revision."""
    if model_name is None:
        model_name = _config.embedding_model_name

    try:
        snapshot_path = snapshot_download(
            model_name,
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        if is_offline_mode():
            raise RuntimeError(
                f"Embedding model '{model_name}' is not available in the local "
                "Hugging Face cache. Run once with OFFLINE=false to download "
                "it, then rerun with OFFLINE=true."
            ) from None
        try:
            snapshot_path = snapshot_download(
                model_name,
                local_files_only=False,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"Could not download embedding model '{model_name}' from "
                "Hugging Face."
            ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Could not resolve embedding model '{model_name}' from the "
            "configured Hugging Face cache."
        ) from exc

    revision = Path(snapshot_path).name
    if not revision:
        raise RuntimeError(
            f"Could not determine the resolved revision for embedding model "
            f"'{model_name}'."
        )
    return f"{model_name}@{revision}"


def _is_loopback_host(host: str) -> bool:
    parsed = urlparse(host)
    return parsed.hostname in {"localhost", "127.0.0.1", "::1"}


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
            os.getenv("OPENAI_MODEL", "gpt-6-luna")
            if actual_provider == "openai"
            else _config.default_model_name
        )
    
    if actual_provider == "openai":
        if is_offline_mode():
            raise ValueError(
                "Offline mode is enabled. Set OFFLINE=false and explicitly "
                "select LLM_PROVIDER=openai to use OpenAI."
            )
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
            if is_offline_mode() and not _is_loopback_host(_config.ollama_host):
                raise ValueError(
                    "Offline mode requires an Ollama host on localhost, "
                    "127.0.0.1, or ::1."
                )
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
        model = SentenceTransformer(
            model_name,
            device="cpu",
            local_files_only=True,
        )
        return model
    except (OSError, RuntimeError, ValueError) as e:
        if is_offline_mode():
            raise RuntimeError(
                f"Embedding model '{model_name}' is not available in the local "
                "Hugging Face cache. Run once with OFFLINE=false to download "
                "it, then rerun with OFFLINE=true."
            ) from e
        try:
            model = SentenceTransformer(
                model_name,
                device="cpu",
                local_files_only=False,
            )
            return model
        except Exception as download_error:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}': "
                f"{str(download_error)}\n\n"
                "Troubleshooting:\n"
                "  1. Download the model: pip install sentence-transformers\n"
                "  2. Load with GPU support (if available): device='cuda'\n"
            ) from download_error


def clear_embedding_model():
    global _config
    if hasattr(_config, '_embedding_transformer'):
        delattr(_config, '_embedding_transformer')


def get_ollama_client():
    from ollama import Client
    return Client(host=_config.ollama_host)


def get_openai_client():
    return OpenAI(api_key=_config.openai_api_key)
