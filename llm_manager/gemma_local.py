# llm_manager/gemma_local.py

import torch
import re
import json
import warnings
import os
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM

print("🔧 Initialisation de Gemma local...")

# ✅ 1. Chargement du token HF si disponible
load_dotenv()
hf_token = os.getenv("HF_TOKEN", None)

# ✅ 2. Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {device}")

# ✅ 3. Chargement modèle/tokenizer
model_name = "google/gemma-7b-it"
tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    token=hf_token
)

# ✅ 4. Extraction JSON robuste
def extract_json_from_output(output: str) -> dict:
    candidates = []

    for match in re.finditer(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL):
        candidates.append(match.group(1).strip())

    if not candidates:
        match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)
        if match:
            candidates.append(match.group(1).strip())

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
        "reasoning": "Failed to parse JSON from Gemma response."
    }

# ✅ 5. Fonction d'appel principale avec fallback
def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, _retry: bool = False) -> dict:
    try:
        print("\n=== 📤 Prompt envoyé à Gemma local ===")
        print(prompt)
        print("========================================\n")

        input_ids = tokenizer(prompt, return_tensors="pt").to(model.device)

        outputs = model.generate(
            **input_ids,
            max_new_tokens=512,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print("\n=== 🔍 Output brut de Gemma local ===")
        print(decoded.strip())
        print("========================================\n")

        parsed = extract_json_from_output(decoded)

        if not _retry and (parsed.get("score") == "N/A" or "reasoning" not in parsed):
            print("⚠️ Gemma a échoué à générer du JSON. Relance avec un prompt renforcé.")
            new_prompt = prompt + (
                "\n\nPlease respond only with valid JSON enclosed in triple backticks like so:\n"
                "```json\n{\"score\": \"0-20\", \"reasoning\": \"...\"}\n```"
            )
            return query_llm(new_prompt, temperature, top_p, _retry=True)

        return parsed

    except Exception as e:
        warnings.warn(f"[Gemma ERROR] {e}")
        return {
            "score": "N/A",
            "reasoning": f"Gemma generation failed: {str(e)}"
        }



# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch
# import warnings
# import re
# import json

# print("🔧 Initialisation de Gemma local...")

# # ✅ 1. Vérification du device
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {device}")

# # ✅ 2. Chargement du modèle
# model_name = "google/gemma-7b-it"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
#     device_map="auto"
# )

# # ✅ 3. Extraction JSON robuste
# def extract_json_from_output(output: str) -> dict:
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
#         "reasoning": "Failed to parse JSON from Gemma response."
#     }

# # ✅ 4. Fonction principale
# def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
#     try:
#         # ✅ Affichage clair du prompt utilisé
#         print("\n=== 📤 Prompt envoyé à Gemma local ===")
#         print(prompt)
#         print("========================================\n")

#         input_ids = tokenizer(prompt, return_tensors="pt").to(model.device)

#         outputs = model.generate(
#             **input_ids,
#             max_new_tokens=512,
#             temperature=temperature,
#             top_p=top_p,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id
#         )

#         decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

#         print("\n=== 🔍 Output brut de Gemma local ===")
#         print(decoded.strip())
#         print("========================================\n")

#         return extract_json_from_output(decoded)

#     except Exception as e:
#         warnings.warn(f"[Gemma ERROR] {e}")
#         return {
#             "score": "N/A",
#             "reasoning": f"Gemma generation failed: {str(e)}"
#         }


# # # llm_manager/gemma_local.py

# # from transformers import AutoTokenizer, AutoModelForCausalLM
# # import torch
# # import warnings
# # import re
# # import json

# # print("🔧 Initialisation de Gemma local...")

# # # ✅ 1. Vérifier le device
# # device = "cuda" if torch.cuda.is_available() else "cpu"
# # print(f"🔧 Using device: {device}")

# # # ✅ 2. Charger tokenizer + modèle
# # model_name = "google/gemma-7b-it"
# # tokenizer = AutoTokenizer.from_pretrained(model_name)
# # model = AutoModelForCausalLM.from_pretrained(
# #     model_name,
# #     torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
# #     device_map="auto"
# # )

# # # ✅ 3. Fonction d'extraction JSON robuste
# # def extract_json_response(output: str) -> dict:
# #     # 1. Cherche un bloc ```json ... ```
# #     match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
# #     if not match:
# #         # 2. Sinon cherche un JSON isolé
# #         match = re.search(r"({.*})", output, re.DOTALL)
# #     if match:
# #         try:
# #             return json.loads(match.group(1).strip())
# #         except json.JSONDecodeError:
# #             return {
# #                 "score": "N/A",
# #                 "reasoning": "Matched a JSON block but failed to decode."
# #             }
# #     return {
# #         "score": "N/A",
# #         "reasoning": "Failed to parse JSON from Gemma response."
# #     }

# # # ✅ 4. Fonction principale
# # def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
# #     try:
# #         input_ids = tokenizer(prompt, return_tensors="pt").to(model.device)

# #         outputs = model.generate(
# #             **input_ids,
# #             max_new_tokens=512,
# #             temperature=temperature,
# #             top_p=top_p,
# #             do_sample=True,
# #             pad_token_id=tokenizer.eos_token_id
# #         )

# #         decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

# #         print("\n=== 🔍 Output brut de Gemma local ===")
# #         print(decoded.strip())
# #         print("========================================\n")

# #         return extract_json_response(decoded)

# #     except Exception as e:
# #         warnings.warn(f"[Gemma ERROR] {e}")
# #         return {
# #             "score": "N/A",
# #             "reasoning": f"Gemma generation failed: {str(e)}"
# #         }
