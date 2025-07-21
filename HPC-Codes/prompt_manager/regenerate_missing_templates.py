import os

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")

EXPERIENCE_LEVELS = ["junior", "senior"]
PROMPT_TYPES = ["zsl", "fsl", "cot", "tot"]
LANGUAGES = {
    "java": ["code", "test"],
    "python": ["code"],
    "cuda": ["code"]
}

DEFAULT_TEMPLATE = """System Prompt:
<Insert system prompt here>

User Prompt:
<Insert user prompt here with {code_snippet}>
"""

def regenerate_missing_templates():
    created = []

    for exp in EXPERIENCE_LEVELS:
        for prompt in PROMPT_TYPES:
            for lang, code_types in LANGUAGES.items():
                for code_type in code_types:
                    filename = f"{prompt}_{lang}_{code_type}.txt"
                    dir_path = os.path.join(TEMPLATE_DIR, exp)
                    file_path = os.path.join(dir_path, filename)

                    if not os.path.isfile(file_path):
                        os.makedirs(dir_path, exist_ok=True)
                        with open(file_path, "w", encoding="utf-8") as f:
                            f.write(DEFAULT_TEMPLATE)
                        created.append(file_path)

    if created:
        print("✅ The following missing prompt templates were created:")
        for path in created:
            print(f"  - {path}")
    else:
        print("✅ All prompt templates were already present. Nothing to generate.")

if __name__ == "__main__":
    regenerate_missing_templates()
