# # llm_manager/qwen_local.py


# llm_manager/qwen_local.py

import os
import re
import json
import torch
import warnings
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM

print("🔧 Initialisation de Qwen local...")

# Charger le token Hugging Face
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise EnvironmentError("❌ Le token Hugging Face (HF_TOKEN) est manquant dans .env.")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {device}")

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    token=hf_token
)

def extract_json_response(output: str) -> dict:
    candidates = []

    # Cas 1 : ```json ... ```
    for match in re.finditer(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL):
        candidates.append(match.group(1).strip())

    # Cas 2 : après "Assistant:"
    if not candidates:
        match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)
        if match:
            candidates.append(match.group(1).strip())

    # Cas 3 : bloc générique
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
        "reasoning": "Failed to parse JSON from Qwen response."
    }

def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, _retry: bool = False) -> dict:
    try:
        messages = [
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        print("\n=== 📤 Prompt envoyé à Qwen local ===")
        print(prompt)
        print("=====================================\n")

        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id
        )

        decoded = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

        print("\n=== 🔍 Output brut de Qwen local ===")
        print(decoded)
        print("========================================\n")

        parsed = extract_json_response(decoded)

        if not _retry and (parsed.get("score") == "N/A" or "reasoning" not in parsed):
            print("⚠️ Qwen a échoué à générer du JSON. Relance avec un prompt renforcé.")
            new_prompt = prompt + (
                "\n\nPlease respond only with valid JSON enclosed in triple backticks like so:\n"
                "```json\n{\"score\": \"0-20\", \"reasoning\": \"...\"}\n```"
            )
            return query_llm(new_prompt, temperature, top_p, _retry=True)

        return parsed

    except Exception as e:
        warnings.warn(f"[Qwen ERROR] {e}")
        return {
            "score": "N/A",
            "reasoning": f"Qwen generation failed: {str(e)}"
        }



# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch
# import json
# import re
# import os
# import warnings
# from dotenv import load_dotenv

# print("🔧 Initialisation de Qwen local...")

# # Charger HF_TOKEN si nécessaire
# load_dotenv()
# hf_token = os.getenv("HF_TOKEN", None)

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {device}")

# MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=hf_token)
# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     device_map="auto",
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     token=hf_token
# )

# def extract_json_response(output: str) -> dict:
#     """
#     Extraction robuste d'un bloc JSON, même en cas de parasites ou de structure imparfaite.
#     """
#     candidates = []

#     # Cas 1 : tous les blocs ```json { ... } ```
#     for match in re.finditer(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL):
#         candidates.append(match.group(1).strip())

#     # Cas 2 : JSON après "Assistant:"
#     if not candidates:
#         match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)
#         if match:
#             candidates.append(match.group(1).strip())

#     # Cas 3 : tout bloc générique { ... }
#     if not candidates:
#         match = re.search(r"({.*})", output, re.DOTALL)
#         if match:
#             candidates.append(match.group(1).strip())

#     for raw_json in candidates:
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
#                 continue

#     return {
#         "score": "N/A",
#         "reasoning": "Failed to parse JSON from Qwen response."
#     }


# def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
#     try:
#         messages = [
#             {"role": "user", "content": prompt}
#         ]
#         text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

#         # ✅ Affichage du prompt avant envoi
#         print("\n=== 📤 Prompt envoyé à Qwen local ===")
#         print(prompt)
#         print("=====================================\n")

#         inputs = tokenizer([text], return_tensors="pt").to(model.device)

#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=512,
#             temperature=temperature,
#             top_p=top_p,
#             pad_token_id=tokenizer.eos_token_id
#         )

#         decoded = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

#         print("\n=== 🔍 Output brut de Qwen local ===")
#         print(decoded)
#         print("========================================\n")

#         return extract_json_response(decoded)

#     except Exception as e:
#         warnings.warn(f"[Qwen ERROR] {e}")
#         return {
#             "score": "N/A",
#             "reasoning": f"Qwen generation failed: {str(e)}"
#         }


# def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
#     try:
#         messages = [
#             {"role": "user", "content": prompt}
#         ]
#         text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         inputs = tokenizer([text], return_tensors="pt").to(model.device)

#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=512,
#             temperature=temperature,
#             top_p=top_p,
#             pad_token_id=tokenizer.eos_token_id
#         )

#         decoded = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

#         print("\n=== 🔍 Output brut de Qwen local ===")
#         print(decoded)
#         print("========================================\n")

#         return extract_json_response(decoded)

#     except Exception as e:
#         warnings.warn(f"[Qwen ERROR] {e}")
#         return {
#             "score": "N/A",
#             "reasoning": f"Qwen generation failed: {str(e)}"
#         }


# llm_manager/qwen_local.py

# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch
# import json
# import re

# print("🔧 Initialisation de Qwen local...")

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {device}")

# MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     device_map="auto",
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
# )

# def extract_json_response(output: str) -> dict:
#     match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
#     if not match:
#         match = re.search(r"({.*})", output, re.DOTALL)
#     if match:
#         try:
#             return json.loads(match.group(1).strip())
#         except json.JSONDecodeError:
#             pass
#     return {
#         "score": "N/A",
#         "reasoning": "Failed to parse JSON from Qwen response."
#     }

# def query_llm(prompt: str, temperature: float, top_p: float) -> dict:
#     messages = [
#         {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
#         {"role": "user", "content": prompt}
#     ]
#     text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     inputs = tokenizer([text], return_tensors="pt").to(model.device)

#     outputs = model.generate(
#         **inputs,
#         max_new_tokens=512,
#         temperature=temperature,
#         top_p=top_p,
#         pad_token_id=tokenizer.eos_token_id
#     )

#     decoded = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

#     print("\n=== 🔍 Output brut de Qwen local ===")
#     print(decoded)
#     print("========================================\n")

#     return extract_json_response(decoded)
