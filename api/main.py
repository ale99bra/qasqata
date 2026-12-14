"""FastAPI application entry point."""

import sys
import os
from pathlib import Path

# Load environment variables from .env file (done via load_dotenv)
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.responses import FileResponse

load_dotenv()

PORT = 8000
HOST = "127.0.0.1"

# Apply CLI provider setup at module level (called during import)
def _setup_cli_provider():
    """Parse CLI arguments and set LLM_PROVIDER environment variable.
    
    This function parses sys.argv to check for the --provider flag and sets 
    LLM_PROVIDER in os.environ if a valid provider is found.
    Valid providers: 'ollama' or 'openai'
    
    Raises SystemExit if an invalid provider is specified via CLI.
    """
    cli_provider = None
    cli_model = None
    cli_online_mode = None
    
    # Iterate through arguments, skipping the first one (script name)
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--help" or arg == "-h":
            print("RAG system flags:\n\t--provider <name>: decide the LLM provider (<name>: ollama/openai).")
            print("\t--model <name>: decide the model (e.g. <name>: gpt-6-luna).")
            print("\t--online (--offline): does (not) allow internet access.")
            print("\t--host <value>: set the host for the FastAPI app (default <value> = 127.0.0.1).")
            print("\t--port <value>: set the port for the FastAPI app (default <value> = 8000).")
            exit()
        if arg == "--provider":
            # Handle --provider followed by value (e.g., --provider ollama)
            if i + 1 < len(args):
                provider_name = args[i + 1].lower()
                cli_provider = provider_name
        if arg == "--model": 
            # Handle --model followed by model name
            if i + 1 < len(args):
                model_name = args[i + 1].lower()
                cli_model = model_name
        if arg == "--online":
            cli_online_mode = True
        if arg == "--offline":
            cli_online_mode = False
        if arg == "--host":
            global HOST
            HOST = str(args[i + 1]) 
        if arg == "--port":
            global PORT
            PORT = int(args[i + 1])
    
    # Validate the provider before setting it
    if cli_provider:
        valid = False
        for v in ("ollama", "openai"):
            if cli_provider == v.lower():
                valid = True
                break
        
        if not valid:
            print(f"Error: Unsupported LLM provider '{cli_provider}'. Must be 'ollama' or 'openai'.")
            sys.exit(1)
        
        os.environ["LLM_PROVIDER"] = cli_provider

    if cli_model and os.environ["LLM_PROVIDER"].lower() == "ollama":
        try:
            import ollama
            ollama_client = ollama.Client(host=os.environ["OLLAMA_HOST"])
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
                    
            if cli_model not in available_models:
                available = available_models[0] if available_models else None
                suggested_model = (
                    f"OLLAMA_DEFAULT_MODEL={available}"
                    if available
                    else "OLLAMA_DEFAULT_MODEL=any-available-model"
                )
                raise ValueError(
                    f"Model '{model_name}' not found on Ollama.\n\n"
                    f"Available models: {available_models}\n\n"
                    f"To use a different model, add to .env:\n"
                    f"  {suggested_model}"
                )
                    
        except ConnectionError:
            raise

        os.environ["OLLAMA_DEFAULT_MODEL"] = cli_model

    elif cli_model and os.environ["LLM_PROVIDER"].lower() == "openai":
        os.environ["OPENAI_MODEL"] = cli_model

    if cli_online_mode == True:
        os.environ["OFFLINE"] = "false"
    elif cli_online_mode == False:
        os.environ["OFFLINE"] = "true"

if __package__:
    from .routes import router
else:
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from api.routes import router

app = FastAPI(title="RAG System API", version="1.0.0")
app.include_router(router)

# Apply CLI provider setup (called during import before config modules)
_setup_cli_provider()


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Serve the lightweight browser interface."""
    page = Path(__file__).resolve().parent / "static" / "index.html"
    return FileResponse(page)

# Start the server when running as main module
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
