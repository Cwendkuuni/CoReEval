# prompt_loader.py - Module prompt_manager
import os

DEFAULT_TEMPLATE_GROUP = "templates"


def get_template_path(template_group: str) -> str:
    """
    Retourne le chemin absolu vers le dossier de templates (ex: templates, templates-2).
    """
    base_dir = os.path.dirname(__file__)
    return os.path.join(base_dir, template_group)


def load_prompt_template(experience_level: str, prompt_type: str, language: str, code_type: str, prompt_group: str = DEFAULT_TEMPLATE_GROUP) -> str:
    """
    Load the appropriate prompt template file based on configuration.

    Args:
        experience_level: 'junior' or 'senior'
        prompt_type: 'zsl', 'fsl', 'cot', 'tot'
        language: 'java', 'python', 'cuda'
        code_type: 'code' or 'test'
        prompt_group: name of the folder containing the prompt templates (default: 'templates')

    Returns:
        Prompt template as a string with placeholders
    """
    template_dir = get_template_path(prompt_group)
    filename = f"{prompt_type.lower()}_{language.lower()}_{code_type.lower()}.txt"
    path = os.path.join(template_dir, experience_level.lower(), filename)

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Prompt template not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_prompt_from_template(template: str, code_snippet: str) -> str:
    """
    Inject the code snippet into the template by replacing known placeholders.

    Args:
        template: The loaded template containing placeholders like {code_snippet}, SOURCE_CODE, TEST_CODE
        code_snippet: The actual source code to insert

    Returns:
        Full prompt with the code injected
    """
    clean_code = code_snippet.strip()

    # Support for all placeholder variants used in the templates
    template = template.replace("{code_snippet}", clean_code)
    template = template.replace("SOURCE_CODE", clean_code)
    template = template.replace("TEST_CODE", clean_code)

    return template




##########################GOOD GOOD BEFORE TEMPLATE 2 ADDING
# # prompt_loader.py - Module prompt_manager
# import os

# TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")

# def load_prompt_template(experience_level: str, prompt_type: str, language: str, code_type: str) -> str:
#     """
#     Load the appropriate prompt template file based on configuration.
#     Args:
#         experience_level: 'junior' or 'senior'
#         prompt_type: 'zsl', 'fsl', 'cot', 'tot'
#         language: 'java', 'python', 'cuda'
#         code_type: 'code' or 'test'
#     Returns:
#         Prompt template as a string with placeholders
#     """
#     filename = f"{prompt_type.lower()}_{language.lower()}_{code_type.lower()}.txt"
#     path = os.path.join(TEMPLATE_DIR, experience_level.lower(), filename)

#     if not os.path.isfile(path):
#         raise FileNotFoundError(f"Prompt template not found: {path}")

#     with open(path, "r", encoding="utf-8") as f:
#         return f.read()


# def build_prompt_from_template(template: str, code_snippet: str) -> str:
#     """
#     Inject the code snippet into the template by replacing known placeholders.
#     Args:
#         template: The loaded template containing placeholders like {code_snippet}, SOURCE_CODE, TEST_CODE
#         code_snippet: The actual source code to insert
#     Returns:
#         Full prompt with the code injected
#     """
#     clean_code = code_snippet.strip()

#     # Support for all placeholder variants used in the templates
#     template = template.replace("{code_snippet}", clean_code)
#     template = template.replace("SOURCE_CODE", clean_code)
#     template = template.replace("TEST_CODE", clean_code)

#     return template


