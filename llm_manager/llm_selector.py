"""
Dispatch LLM request to appropriate backend based on model name
"""

def query_llm_model(model: str, prompt: str, temperature: float, top_p: float) -> dict:
    model = model.lower()
    if model == "gpt-4o":
        from llm_manager.gpt_4o import query_llm
    elif model == "mistral":
        from llm_manager.mistral import query_llm
    elif model == "claude":
        from llm_manager.claude import query_llm
    elif model == "gemini":
        from llm_manager.gemini import query_llm
    elif model == "deepseek":
        from llm_manager.deepseek import query_llm
    elif model == "llama":
        from llm_manager.llama import query_llm
    elif model == "mistral-local":
        from llm_manager.mistral_local import query_llm  
    elif model == "qwen-local":
        from llm_manager.qwen_local import query_llm
    elif model == "falcon-local":
        from llm_manager.falcon_local import query_llm
    elif model == "gemma-local":
        from llm_manager.gemma_local import query_llm
    elif model == "phi-local":
        from llm_manager.phi_local import query_llm
    elif model == "deepseek-local":
        from llm_manager.deepseek_local import query_llm
    elif model == "llama3-local":
        from llm_manager.llama3_local import query_llm
    elif model == "scalabrino":
        from llm_manager.scalabrino_model import query_llm


        
    
    
            
    # elif model == "mistral-local":
    #     from llm_manager.llm_local_mistral import query_llm
    else:
        raise ValueError(f"Unsupported model: {model}")

    return query_llm(prompt=prompt, temperature=temperature, top_p=top_p)
    
    


