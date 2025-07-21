import os

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")

EXPERIENCE_LEVELS = ["junior", "senior"]
PROMPT_TYPES = ["zsl", "fsl", "cot", "tot"]
LANGUAGES = {
    "java": ["code", "test"],
    "python": ["code"],
    "cuda": ["code"]
}

def validate_prompt_templates():
    missing = []

    for exp in EXPERIENCE_LEVELS:
        for prompt in PROMPT_TYPES:
            for lang, code_types in LANGUAGES.items():
                for code_type in code_types:
                    filename = f"{prompt}_{lang}_{code_type}.txt"
                    path = os.path.join(TEMPLATE_DIR, exp, filename)
                    if not os.path.isfile(path):
                        missing.append(path)

    if missing:
        print("❌ Missing prompt templates:")
        for path in missing:
            print(f"  - {path}")
    else:
        print("✅ All prompt templates are present and accounted for.")

if __name__ == "__main__":
    validate_prompt_templates()
