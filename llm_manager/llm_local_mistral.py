"""
Wrapper local pour Mistral 7B Instruct (pipeline HuggingFace)
Format de sortie conforme au pipeline LLM principal.
"""

from llm_manager.mistral_local import run_local_mistral

def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
    """
    Appelle le modèle local Mistral 7B avec les paramètres de génération.

    Args:
        prompt (str): Le prompt complet (formatté si besoin)
        temperature (float): Température d'échantillonnage
        top_p (float): Top-p nucleus sampling

    Returns:
        dict: {
            "model": "mistral-local",
            "output": <réponse texte>
        }
    """
    try:
        response = run_local_mistral(prompt=prompt, temperature=temperature, top_p=top_p)
        return {
            "model": "mistral-local",
            "output": response
        }
    except Exception as e:
        return {
            "model": "mistral-local",
            "output": f"[ERROR] Failed to generate response: {str(e)}"
        }
