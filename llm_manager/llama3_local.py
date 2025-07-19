# llm_manager/llama3_local.py

# llm_manager/llama3_local.py

import os
import re
import json
import torch
import warnings
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# === Initialisation ===
print("🔧 Initialisation de LLaMA 3 local...")

# Charger HF_TOKEN
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise EnvironmentError("❌ Le token Hugging Face (HF_TOKEN) est manquant dans .env.")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {device}")

model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    token=hf_token
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    pad_token_id=tokenizer.eos_token_id
)

def extract_json_from_output(output: str) -> dict:
    candidates = []

    # Cas 1 : blocs entre triple backticks
    for match in re.finditer(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL):
        candidates.append(match.group(1).strip())

    # Cas 2 : après "Assistant:"
    if not candidates:
        match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)
        if match:
            candidates.append(match.group(1).strip())

    # Cas 3 : JSON brut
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
        "reasoning": "Failed to parse JSON from LLaMA 3 response."
    }

def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, _retry: bool = False) -> dict:
    try:
        print("\n=== 📤 Prompt envoyé à LLaMA 3 local ===")
        print(prompt)
        print("========================================\n")

        outputs = generator(
            prompt,
            max_new_tokens=512,
            temperature=temperature,
            top_p=top_p,
            do_sample=True
        )

        output_text = outputs[0]["generated_text"]

        print("\n=== 🔍 Output brut de LLaMA 3 local ===")
        print(output_text.strip())
        print("========================================\n")

        parsed = extract_json_from_output(output_text)

        if not _retry and (parsed.get("score") == "N/A" or "reasoning" not in parsed):
            print("⚠️ LLaMA 3 a échoué à générer du JSON. Relance avec un prompt renforcé.")
            new_prompt = prompt + (
                "\n\nPlease respond only with valid JSON enclosed in triple backticks like so:\n"
                "```json\n{\"score\": \"0-20\", \"reasoning\": \"...\"}\n```"
            )
            return query_llm(new_prompt, temperature, top_p, _retry=True)

        return parsed

    except Exception as e:
        warnings.warn(f"[LLaMA 3 ERROR] {e}")
        return {
            "score": "N/A",
            "reasoning": f"LLaMA 3 generation failed: {str(e)}"
        }


# import os
# import re
# import json
# import torch
# import warnings
# from dotenv import load_dotenv
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # Charger les variables d'environnement (HF_TOKEN)
# load_dotenv()
# hf_token = os.getenv("HF_TOKEN", None)

# print("🔧 Initialisation de LLaMA 3 local...")

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {device}")

# model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

# tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
# model = AutoModelForCausalLM.from_pretrained(
#     model_id,
#     device_map="auto",  # ✅ Ne surtout pas forcer "cuda"
#     torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
#     token=hf_token
# )

# def extract_json_from_output(output: str) -> dict:
#     """
#     Essaie d'extraire le **premier** bloc JSON valide, même s’il est suivi de parasites comme des ``` répétés.
#     """
#     candidates = []

#     # Cas 1 : tous les blocs entre balises ```
#     for match in re.finditer(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL):
#         candidates.append(match.group(1).strip())

#     # Cas 2 : JSON après "Assistant:"
#     if not candidates:
#         match = re.search(r"Assistant:\s*({.*})", output, re.DOTALL)
#         if match:
#             candidates.append(match.group(1).strip())

#     # Cas 3 : tout bloc générique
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
#         "reasoning": "Failed to parse JSON from LLaMA 3 response."
#     }



# def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
#     try:
#         inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=512,
#             temperature=temperature,
#             top_p=top_p,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id,
#             eos_token_id=tokenizer.eos_token_id
#         )

#         decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

#         print("\n=== 🔍 Output brut de LLaMA 3 local ===")
#         print(decoded)
#         print("========================================\n")

#         return extract_json_from_output(decoded)

#     except Exception as e:
#         warnings.warn(f"[LLaMA 3 ERROR] {e}")
#         return {
#             "score": "N/A",
#             "reasoning": f"LLaMA 3 generation failed: {str(e)}"
#         }


# # # llm_manager/llama3_local.py

# # import os
# # import re
# # import json
# # import torch
# # import warnings
# # from dotenv import load_dotenv
# # from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# # print("🔧 Initialisation de LLaMA 3 local...")

# # # Chargement sécurisé du token Hugging Face
# # load_dotenv()
# # hf_token = os.getenv("HF_TOKEN")
# # if not hf_token:
# #     raise EnvironmentError("❌ Le token Hugging Face n'est pas défini dans .env (HF_TOKEN).")

# # # Détection du device
# # device = "cuda" if torch.cuda.is_available() else "cpu"
# # print(f"🔧 Using device: {device}")

# # model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

# # tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
# # model = AutoModelForCausalLM.from_pretrained(
# #     model_id,
# #     torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
# #     device_map="auto",
# #     token=hf_token
# # )

# # generator = pipeline(
# #     "text-generation",
# #     model=model,
# #     tokenizer=tokenizer
# # )

# # # ✅ Fonction utilisée par main.py
# # def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, **kwargs) -> dict:
# #     try:
# #         terminators = [
# #             tokenizer.eos_token_id,
# #             tokenizer.convert_tokens_to_ids("<|eot_id|>") if "<|eot_id|>" in tokenizer.get_vocab() else tokenizer.eos_token_id
# #         ]

# #         outputs = generator(
# #             prompt,
# #             max_new_tokens=512,
# #             temperature=temperature,
# #             top_p=top_p,
# #             do_sample=True,
# #             eos_token_id=terminators
# #         )

# #         output_text = outputs[0]["generated_text"]
# #         print("\n=== 🔍 Output brut de LLaMA 3 local ===")
# #         print(output_text)
# #         print("========================================\n")

# #         # Extraction JSON robuste
# #         match = re.search(r"```(?:json)?\s*({.*?})\s*```", output_text, re.DOTALL)
# #         if not match:
# #             match = re.search(r"({.*})", output_text, re.DOTALL)

# #         if match:
# #             try:
# #                 return json.loads(match.group(1).strip())
# #             except json.JSONDecodeError:
# #                 pass

# #         return {
# #             "score": "N/A",
# #             "reasoning": "LLaMA 3 generation failed: Could not parse JSON."
# #         }

# #     except Exception as e:
# #         warnings.warn(f"[LLaMA 3 ERROR] {e}")
# #         return {
# #             "score": "N/A",
# #             "reasoning": f"LLaMA 3 generation failed: {str(e)}"
# #         }

