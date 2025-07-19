# # llm_manager/mistral_local.py
# llm_manager/mistral_local.py

import torch
import re
import json
import warnings
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from dotenv import load_dotenv

# === Initialisation ===
print("🔧 Initialisation de Mistral local...")

# Charger HF_TOKEN depuis .env
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise EnvironmentError("❌ Le token Hugging Face (HF_TOKEN) est manquant dans .env.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {DEVICE}")

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    token=hf_token
)

llm_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    pad_token_id=tokenizer.eos_token_id
)

def extract_json_response(output: str) -> dict:
    match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
    if not match:
        match = re.search(r"({.*})", output, re.DOTALL)

    if match:
        raw_json = match.group(1).strip()
        try:
            return json.loads(raw_json)
        except json.JSONDecodeError:
            print("⚠️ JSON détecté mais invalide — tentative de correction...")
            corrected = raw_json.replace("\n", " ").replace("\r", " ")
            corrected = corrected.replace("“", "\"").replace("”", "\"")
            corrected = re.sub(r",\s*}", "}", corrected)
            corrected = re.sub(r",\s*]", "]", corrected)
            try:
                return json.loads(corrected)
            except json.JSONDecodeError:
                pass

    return {
        "score": "N/A",
        "reasoning": "Failed to parse JSON from Mistral local output."
    }

def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, _retry: bool = False) -> dict:
    messages = [
        {"role": "system", "content": "You are a software engineering assistant."},
        {"role": "user", "content": prompt}
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    print("\n=== 📤 Prompt envoyé à Mistral local ===")
    print(formatted_prompt)
    print("========================================\n")

    try:
        output = llm_pipeline(
            formatted_prompt,
            max_new_tokens=512,
            do_sample=True,
            temperature=temperature,
            top_p=top_p
        )

        generated = output[0]["generated_text"]

        print("\n=== 🔍 Output brut de Mistral local ===")
        print(generated.strip())
        print("========================================\n")

        parsed = extract_json_response(generated)

        if not _retry and (parsed.get("score") == "N/A" or "reasoning" not in parsed):
            print("⚠️ Mistral a échoué à générer du JSON. Relance avec un prompt renforcé.")
            new_prompt = prompt + (
                "\n\nPlease respond only with valid JSON enclosed in triple backticks like so:\n"
                "```json\n{\"score\": \"0-20\", \"reasoning\": \"...\"}\n```"
            )
            return query_llm(new_prompt, temperature, top_p, _retry=True)

        return parsed

    except Exception as e:
        warnings.warn(f"[Mistral ERROR] {e}")
        return {
            "score": "N/A",
            "reasoning": f"Mistral generation failed due to: {str(e)}"
        }



# import torch
# import re
# import json
# from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# # === Initialisation unique ===
# print("🔧 Initialisation de Mistral local...")

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {DEVICE}")

# # Chargement du tokenizer et du modèle
# MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     device_map="auto",  # pour accelerate
#     torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
# )

# # Pipeline de génération (chargé une seule fois)
# llm_pipeline = pipeline(
#     "text-generation",
#     model=model,
#     tokenizer=tokenizer,
#     return_full_text=False,
#     pad_token_id=tokenizer.eos_token_id
# )

# # === Fonction d'appel ===
# def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
#     messages = [
#         {"role": "system", "content": "You are a software engineering assistant."},
#         {"role": "user", "content": prompt}
#     ]

#     # Chat format (comme pour Mistral instruct)
#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     # Appel pipeline
#     output = llm_pipeline(
#         formatted_prompt,
#         max_new_tokens=512,
#         do_sample=True,
#         temperature=temperature,
#         top_p=top_p
#     )

#     generated = output[0]["generated_text"]

#     print("\n=== 🔍 Output brut de Mistral local ===")
#     print(generated)
#     print("========================================\n")

#     # Extraction JSON
#     match = re.search(r"```(?:json)?\s*({.*?})\s*```", generated, re.DOTALL)
#     if not match:
#         match = re.search(r"({.*})", generated, re.DOTALL)

#     if match:
#         try:
#             return json.loads(match.group(1).strip())
#         except json.JSONDecodeError:
#             pass

#     return {
#         "score": "N/A",
#         "reasoning": "Failed to parse JSON from Mistral local output."
#     }

# ######GOOOOD
# # # llm_manager/mistral_local.py

# # from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
# # import torch
# # import re
# # import json

# # print("🔧 Initialisation de Mistral local...")

# # # ✅ 1. Vérifier le device
# # device = "cuda" if torch.cuda.is_available() else "cpu"
# # print(f"🔧 Using device: {device}")

# # # ✅ 2. Charger tokenizer + modèle UNE FOIS avec accelerate
# # tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")

# # model = AutoModelForCausalLM.from_pretrained(
# #     "mistralai/Mistral-7B-Instruct-v0.3",
# #     device_map="auto",  # auto-placement via Accelerate
# #     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
# # )

# # # ✅ 3. Créer le pipeline une seule fois
# # llm_pipeline = pipeline(
# #     "text-generation",
# #     model=model,
# #     tokenizer=tokenizer,
# #     return_full_text=False  # éviter de réinclure le prompt
# # )

# # # ✅ 4. Extraction robuste du JSON
# # def extract_json_response(output: str) -> dict:
# #     match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
# #     if not match:
# #         match = re.search(r"({.*})", output, re.DOTALL)
# #     if match:
# #         try:
# #             return json.loads(match.group(1).strip())
# #         except json.JSONDecodeError:
# #             pass
# #     return {
# #         "score": "N/A",
# #         "reasoning": "Failed to parse JSON from Mistral local output."
# #     }

# # # ✅ 5. Fonction utilisée par le pipeline principal
# # def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
# #     messages = [
# #         {"role": "system", "content": "You are a software engineering assistant."},
# #         {"role": "user", "content": prompt}
# #     ]

# #     formatted_prompt = tokenizer.apply_chat_template(
# #         messages,
# #         tokenize=False,
# #         add_generation_prompt=True
# #     )

# #     output = llm_pipeline(
# #         formatted_prompt,
# #         max_new_tokens=512,
# #         do_sample=True,
# #         temperature=temperature,
# #         top_p=top_p,
# #         pad_token_id=tokenizer.eos_token_id
# #     )

# #     generated = output[0]["generated_text"]

# #     print("\n=== 🔍 Output brut de Mistral local ===")
# #     print(generated)
# #     print("========================================\n")

# #     return extract_json_response(generated)

