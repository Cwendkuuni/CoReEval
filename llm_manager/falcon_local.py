# # llm_manager/falcon_local.py
# llm_manager/falcon_local.py

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import re
import json
import warnings

print("🔧 Initialisation de Falcon3 local...")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔧 Using device: {device}")

model_name = "tiiuae/Falcon3-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

def extract_json_response(output: str) -> dict:
    # 1. Bloc triple backticks
    match = re.search(r"```(?:json)?\s*({.*?})\s*```", output, re.DOTALL)
    # 2. Bloc brut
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
        "reasoning": "Failed to parse JSON from Falcon3 output."
    }

def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9, _retry: bool = False) -> dict:
    messages = [
        {"role": "system", "content": "You are a helpful friendly assistant Falcon3 from TII, try to follow instructions as much as possible."},
        {"role": "user", "content": prompt}
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    print("\n=== 📤 Prompt envoyé à Falcon3 local ===")
    print(formatted_prompt)
    print("========================================\n")

    try:
        inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        # Extrait uniquement la partie générée
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)

        print("\n=== 🔍 Output brut de Falcon3 local ===")
        print(decoded.strip())
        print("========================================\n")

        parsed = extract_json_response(decoded)

        # 🔁 Si JSON invalide → renforcement + relance une seule fois
        if not _retry and (parsed.get("score") == "N/A" or "reasoning" not in parsed):
            print("⚠️ Falcon3 a échoué à générer du JSON. Relance avec un prompt renforcé.")
            new_prompt = prompt + (
                "\n\nPlease respond only with valid JSON enclosed in triple backticks like so:\n"
                "```json\n{\"score\": \"0-20\", \"reasoning\": \"...\"}\n```"
            )
            return query_llm(new_prompt, temperature, top_p, _retry=True)

        return parsed

    except Exception as e:
        warnings.warn(f"[Falcon3 ERROR] {e}")
        return {
            "score": "N/A",
            "reasoning": f"Falcon3 generation failed due to: {str(e)}"
        }



# # llm_manager/falcon_local.py

# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch
# import re
# import json
# import warnings

# print("🔧 Initialisation de Falcon3 local...")

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"🔧 Using device: {device}")

# model_name = "tiiuae/Falcon3-7B-Instruct"

# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     device_map="auto"
# )

# def extract_json_response(output: str) -> dict:
#     # 🔎 Match contenu JSON encadré par ``` ou brut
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
#         "reasoning": "Failed to parse JSON from Falcon3 output."
#     }

# def query_llm(prompt: str, temperature: float = 0.7, top_p: float = 0.9) -> dict:
#     messages = [
#         {"role": "system", "content": "You are a helpful friendly assistant Falcon3 from TII, try to follow instructions as much as possible."},
#         {"role": "user", "content": prompt}
#     ]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )

#     inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)

#     try:
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=256,
#             temperature=temperature,
#             top_p=top_p,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id
#         )

#         generated_ids = [
#             output_ids[len(input_ids):]
#             for input_ids, output_ids in zip(inputs["input_ids"], outputs)
#         ]

#         response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

#         print("\n=== 🔍 Output brut de Falcon3 local ===")
#         print(response)
#         print("========================================\n")

#         return extract_json_response(response)

#     except Exception as e:
#         warnings.warn(f"[Falcon3 ERROR] {e}")
#         return {
#             "score": "N/A",
#             "reasoning": "Falcon3 generation failed due to an internal error."
#         }

