# llm_manager/phi_local.py

import torch
import warnings
import json
import re
import os
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

print("🔧 Initialisation de Phi-3 local...")

# Chargement du token HF si requis (pas strictement nécessaire pour Phi-3 mais on uniformise)
load_dotenv()
hf_token = os.getenv("HF_TOKEN", None)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {device}")

model_name = "microsoft/Phi-3-mini-4k-instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True,
    token=hf_token
)

def extract_json_from_output(output: str) -> dict:
    candidates = []

    # Bloc ```json
    for match in re.finditer(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL):
        candidates.append(match.group(1).strip())

    # Après "Assistant:"
    if not candidates:
        match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)
        if match:
            candidates.append(match.group(1).strip())

    # Générique
    if not candidates:
        match = re.search(r"({.*})", output, re.DOTALL)
        if match:
            candidates.append(match.group(1).strip())

    for raw_json in candidates:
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
                continue

    return {
        "score": "N/A",
        "reasoning": "Failed to parse JSON from Phi-3 response."
    }

def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, _retry: bool = False) -> dict:
    try:
        messages = [
            {"role": "system", "content": "You are an expert senior software engineer specializing in code readability."},
            {"role": "user", "content": prompt}
        ]

        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        print("\n=== 📤 Prompt envoyé à Phi-3 local ===")
        print(prompt)
        print("========================================\n")

        inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=False
        )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print("\n=== 🔍 Output brut de Phi-3 local ===")
        print(decoded)
        print("========================================\n")

        parsed = extract_json_from_output(decoded)

        if not _retry and (parsed.get("score") == "N/A" or "reasoning" not in parsed):
            print("⚠️ Phi-3 a échoué à générer du JSON. Relance avec un prompt renforcé.")
            new_prompt = prompt + (
                "\n\nPlease respond only with valid JSON enclosed in triple backticks like so:\n"
                "```json\n{\"score\": \"0-20\", \"reasoning\": \"...\"}\n```"
            )
            return query_llm(new_prompt, temperature, top_p, _retry=True)

        return parsed

    except Exception as e:
        warnings.warn(f"[Phi-3 ERROR] {e}")
        return {
            "score": "N/A",
            "reasoning": f"Phi-3 generation failed: {str(e)}"
        }


# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch
# import warnings
# import json
# import re

# print("🔧 Initialisation de Phi-3 local...")

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {device}")

# model_name = "microsoft/Phi-3-mini-4k-instruct"

# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     device_map="auto",
#     trust_remote_code=True,
# )

# def extract_json_from_output(output: str) -> dict:
#     """
#     Essaie d'extraire un bloc JSON valide à partir d'une chaîne retournée par le LLM, avec ou sans balises ```.
#     """
#     match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
#     if not match:
#         match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)
#     if not match:
#         match = re.search(r"({.*})", output, re.DOTALL)

#     if match:
#         raw_json = match.group(1).strip()
#         try:
#             return json.loads(raw_json)
#         except json.JSONDecodeError:
#             print("⚠️ JSON détecté mais invalide — tentative de correction...")

#             corrected = raw_json.replace("\n", " ").replace("\r", " ")
#             corrected = corrected.replace("“", "\"").replace("”", "\"")
#             corrected = re.sub(r",\s*}", "}", corrected)
#             corrected = re.sub(r",\s*]", "]", corrected)

#             try:
#                 return json.loads(corrected)
#             except json.JSONDecodeError:
#                 pass

#     return {
#         "score": "N/A",
#         "reasoning": "Failed to parse JSON from Phi-3 response."
#     }

# def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
#     try:
#         messages = [
#             {"role": "system", "content": "You are an expert senior software engineer specializing in code readability."},
#             {"role": "user", "content": prompt}
#         ]

#         formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

#         # ✅ Affichage du prompt envoyé
#         print("\n=== 📤 Prompt envoyé à Phi-3 local ===")
#         print(prompt)
#         print("========================================\n")

#         inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)

#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=512,
#             temperature=temperature,
#             top_p=top_p,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id,
#             use_cache=False  # ✅ Empêche les erreurs liées à DynamicCache
#         )

#         decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

#         print("\n=== 🔍 Output brut de Phi-3 local ===")
#         print(decoded)
#         print("========================================\n")

#         return extract_json_from_output(decoded)

#     except Exception as e:
#         warnings.warn(f"[Phi-3 ERROR] {e}")
#         return {
#             "score": "N/A",
#             "reasoning": f"Phi-3 generation failed: {str(e)}"
#         }

# # # llm_manager/phi_local.py

# # from transformers import AutoModelForCausalLM, AutoTokenizer
# # import torch
# # import warnings
# # import json
# # import re

# # print("🔧 Initialisation de Phi-3 local...")

# # device = "cuda" if torch.cuda.is_available() else "cpu"
# # print(f"🔧 Using device: {device}")

# # model_name = "microsoft/Phi-3-mini-4k-instruct"

# # tokenizer = AutoTokenizer.from_pretrained(model_name)
# # model = AutoModelForCausalLM.from_pretrained(
# #     model_name,
# #     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
# #     device_map="auto",
# #     trust_remote_code=True,
# # )

# # def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
# #     try:
# #         messages = [
# #             {"role": "system", "content": "You are an expert senior software engineer specializing in code readability."},
# #             {"role": "user", "content": prompt}
# #         ]

# #         formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
# #         inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)

# #         outputs = model.generate(
# #             **inputs,
# #             max_new_tokens=512,
# #             temperature=temperature,
# #             top_p=top_p,
# #             do_sample=True,
# #             pad_token_id=tokenizer.eos_token_id,
# #             use_cache=False  # ✅ Empêche l'erreur liée à DynamicCache
# #         )

# #         decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

# #         print("\n=== 🔍 Output brut de Phi-3 local ===")
# #         print(decoded)
# #         print("========================================\n")

# #         # Extraction JSON robuste
# #         match = re.search(r"```(?:json)?\s*({.*?})\s*```", decoded, re.DOTALL)
# #         if not match:
# #             match = re.search(r"({.*})", decoded, re.DOTALL)

# #         if match:
# #             try:
# #                 return json.loads(match.group(1).strip())
# #             except json.JSONDecodeError:
# #                 pass

# #         return {
# #             "score": "N/A",
# #             "reasoning": "Failed to parse JSON from Phi-3 response."
# #         }

# #     except Exception as e:
# #         warnings.warn(f"[Phi-3 ERROR] {e}")
# #         return {
# #             "score": "N/A",
# #             "reasoning": f"Phi-3 generation failed: {str(e)}"
# #         }

