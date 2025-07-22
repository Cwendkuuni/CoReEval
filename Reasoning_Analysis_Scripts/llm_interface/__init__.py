# reasoning_analysis/llm_interface/__init__.py

from . import openai_wrapper, deepseek_wrapper

def get_llm_client(name: str):
    if name == "openai":
        return openai_wrapper
    elif name == "deepseek":
        return deepseek_wrapper
    else:
        raise ValueError(f"Unknown LLM client: {name}")

