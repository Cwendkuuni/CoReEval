# llm_manager/deepseek_local.py

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import warnings
import re
import json
import os
from dotenv import load_dotenv

print("🔧 Initialisation de DeepSeek local...")

# ✅ 1. Chargement HF_TOKEN si requis
load_dotenv()
hf_token = os.getenv("HF_TOKEN", None)

# ✅ 2. Détection du device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {device}")

# ✅ 3. Modèle + tokenizer
model_name = "deepseek-ai/deepseek-llm-7b-chat"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    trust_remote_code=True,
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
        "reasoning": "Failed to parse JSON from DeepSeek response."
    }

# ✅ 5. Appel principal avec fallback
def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, _retry: bool = False) -> dict:
    try:
        print("\n=== 📤 Prompt envoyé à DeepSeek local ===")
        print(prompt)
        print("========================================\n")

        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print("\n=== 🔍 Output brut de DeepSeek local ===")
        print(decoded)
        print("========================================\n")

        parsed = extract_json_from_output(decoded)

        if not _retry and (parsed.get("score") == "N/A" or "reasoning" not in parsed):
            print("⚠️ DeepSeek a échoué à générer du JSON. Relance avec un prompt renforcé.")
            reinforced_prompt = prompt + (
                "\n\nPlease respond only with valid JSON enclosed in triple backticks like so:\n"
                "```json\n{\"score\": \"0-20\", \"reasoning\": \"...\"}\n```"
            )
            return query_llm(reinforced_prompt, temperature, top_p, _retry=True)

        return parsed

    except Exception as e:
        warnings.warn(f"[DeepSeek ERROR] {e}")
        return {
            "score": "N/A",
            "reasoning": f"DeepSeek generation failed: {str(e)}"
        }



# # llm_manager/deepseek_local.py
# # llm_manager/deepseek_local.py

# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch
# import warnings
# import re
# import json
# import os
# from dotenv import load_dotenv

# # Charger les variables d'environnement (HF_TOKEN si nécessaire)
# load_dotenv()
# hf_token = os.getenv("HF_TOKEN", None)

# print("🔧 Initialisation de DeepSeek local...")

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {device}")

# model_name = "deepseek-ai/deepseek-llm-7b-chat"
# tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=hf_token)
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     device_map="auto",
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     trust_remote_code=True,
#     token=hf_token
# )

# def extract_json_from_output(output: str) -> dict:
#     """
#     Essaie d'extraire un bloc JSON valide à partir d'une chaîne retournée par un LLM, avec ou sans balises ```.
#     """
#     # Cas 1 : bloc entre backticks ```json ... ```
#     match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)

#     # Cas 2 : bloc JSON après "Assistant:" ou en ligne seule
#     if not match:
#         match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)

#     # Cas 3 : bloc JSON générique
#     if not match:
#         match = re.search(r"({.*})", output, re.DOTALL)

#     if match:
#         raw_json = match.group(1).strip()
#         try:
#             return json.loads(raw_json)
#         except json.JSONDecodeError:
#             print("⚠️ JSON détecté mais invalide — tentative de correction...")

#             # Tentative simple de réparation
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
#         "reasoning": "Failed to parse JSON from DeepSeek response."
#     }

# def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
#     try:
#         messages = [
#             {"role": "user", "content": prompt}
#         ]

#         formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)

#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=512,
#             temperature=temperature,
#             top_p=top_p,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id
#         )

#         decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

#         print("\n=== 🔍 Output brut de DeepSeek local ===")
#         print(decoded)
#         print("========================================\n")

#         return extract_json_from_output(decoded)

#     except Exception as e:
#         warnings.warn(f"[DeepSeek ERROR] {e}")
#         return {
#             "score": "N/A",
#             "reasoning": f"DeepSeek generation failed: {str(e)}"
#         }

# #######################################""
# # from transformers import AutoTokenizer, AutoModelForCausalLM
# # import torch
# # import warnings
# # import re
# # import json

# # print("🔧 Initialisation de DeepSeek local...")

# # device = "cuda" if torch.cuda.is_available() else "cpu"
# # print(f"🔧 Using device: {device}")

# # model_name = "deepseek-ai/deepseek-llm-7b-chat"
# # tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# # model = AutoModelForCausalLM.from_pretrained(
# #     model_name,
# #     device_map="auto",
# #     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
# #     trust_remote_code=True
# # )

# # def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
# #     try:
# #         messages = [
# #             {
# #                 "role": "system",
# #                 "content": (
# #                     "You are an experienced senior software engineer specialized in code quality assessment and readability evaluation. "
# #                     "Evaluate provided Java code on a scale from 0 (unreadable) to 20 (highly readable) based on naming clarity, structure, "
# #                     "indentation, comments, complexity, and overall clarity.\n"
# #                     "Respond ONLY with JSON:\n"
# #                     "{\n\"score\": \"0-20\",\n\"reasoning\": \"concise justification, max 450 chars\"\n}\n"
# #                     "Please ensure the complete JSON format is placed between the three quotes ``` ``` for easy extraction."
# #                 ),
# #             },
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
# #             pad_token_id=tokenizer.eos_token_id
# #         )

# #         decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

# #         print("\n=== 🔍 Output brut de DeepSeek local ===")
# #         print(decoded)
# #         print("========================================\n")

# #         # ✅ Extraction robuste
# #         # Cas 1 : avec balises ```json
# #         match = re.search(r"```(?:json)?\s*({.*?})\s*```", decoded, re.DOTALL)

# #         # Cas 2 : sans balises, mais avec bloc JSON isolé
# #         if not match:
# #             match = re.search(r"(?s)Assistant:\s*({.*})", decoded)
        
# #         # Cas 3 : fallback sur tout bloc JSON
# #         if not match:
# #             match = re.search(r"({.*})", decoded, re.DOTALL)

# #         if match:
# #             try:
# #                 return json.loads(match.group(1).strip())
# #             except json.JSONDecodeError:
# #                 print("⚠️ Échec du parsing JSON : contenu trouvé mais invalide.")
# #                 pass

# #         return {
# #             "score": "N/A",
# #             "reasoning": "Failed to parse JSON from DeepSeek response."
# #         }

# #     except Exception as e:
# #         warnings.warn(f"[DeepSeek ERROR] {e}")
# #         return {
# #             "score": "N/A",
# #             "reasoning": f"DeepSeek generation failed: {str(e)}"
# #         }

